# src/encoders/clip_encoder.py (R-ODC Patch-wise 版)

import torch
import torch.nn as nn
from transformers import CLIPVisionModel
from peft import get_peft_model, LoraConfig
from src.config import Config
from src.utils import logger

class LoRAFeatureExtractor(nn.Module):
    def __init__(self, config: Config):
        """
        R-ODC 专用特征提取器 - Patch-wise 升级版
        Math: F_patches = LayerNorm(Projection(E_patches(x)))
        """
        super().__init__()

        local_model_path = config.pretrained_model_path
        logger.print_info(f"Loading CLIP Vision from {local_model_path}")
        self.feature_dim = getattr(config, 'feature_dim', 1024) 

        # 2. 加载基础模型
        try:
            base_model = CLIPVisionModel.from_pretrained(
                local_model_path, 
                local_files_only=True
            )
        except Exception as e:
            raise RuntimeError(f"无法从本地路径加载 CLIP Vision Model: {e}")

        self.vfm_output_dim = base_model.config.hidden_size # 1024
        logger.print_info(f"VFM 原始输出维度: {self.vfm_output_dim}")

        # 3. 注入 LoRA
        if hasattr(config, 'peft') and config.peft.enabled:
            logger.print_info("--- 正在为 R-CDC 注入 LoRA ---")
            lora_config = LoraConfig(
                r=config.peft.lora.rank,
                lora_alpha=config.peft.lora.alpha,
                target_modules=["q_proj", "v_proj"], 
                lora_dropout=config.peft.lora.dropout,
                bias="none"
            )
            self.backbone = get_peft_model(base_model, lora_config)
            self.backbone.print_trainable_parameters()
        else:
            self.backbone = base_model

        # 4. 维度投影 (MLP 或 Linear)
        # 注意：PyTorch 的 nn.Linear 在处理 [B, N, D] 输入时，会自动作用在最后一个维度 D 上
        use_mlp = getattr(config, 'use_mlp', False)

        if use_mlp:
            logger.print_info(f"🚀 [Exp 3] 启用 MLP 非线性投影 (Patch-wise): {self.vfm_output_dim} -> ReLU -> {self.feature_dim}")
            self.projection = nn.Sequential(
                nn.Linear(self.vfm_output_dim, self.vfm_output_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(self.vfm_output_dim, self.feature_dim)
            )
        else:
            if self.vfm_output_dim != self.feature_dim:
                self.projection = nn.Linear(self.vfm_output_dim, self.feature_dim)
            else:
                self.projection = nn.Identity()

        # 5. [R-ODC 核心] LayerNorm 
        # 同样作用于最后一个维度，确保每个 Patch 的特征分布都稳定
        self.norm = nn.LayerNorm(self.feature_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [Batch, 3, 224, 224]
        Returns:
            F: [Batch, N, Feature_Dim]  <-- 注意：维度从 2D 变为 3D
        """
        
        # 1. 通过 Backbone 提取特征
        if hasattr(self.backbone, "base_model") and hasattr(self.backbone.base_model, "forward"):
            outputs = self.backbone.base_model(pixel_values=pixel_values, return_dict=True)
        else:
            outputs = self.backbone(pixel_values=pixel_values, return_dict=True)

        # 2. 提取 Patch 特征 (核心修改点！)
        # last_hidden_state 维度: [Batch, N+1, 1024] (1个CLS + N 个 Patch)
        # 我们切片去掉第 0 位的 CLS token，保留所有空间 Patch
        all_tokens = outputs.last_hidden_state  # [B, N+1, 1024]
        patch_features = all_tokens[:, 1:, :]   # [B, N, 1024]
        
        # 3. 投影与归一化
        # [B, N, 1024] -> [B, N, Feature_Dim]
        features = self.projection(patch_features)
        F_patches = self.norm(features)

        return F_patches

    @property
    def output_dim(self):
        return self.feature_dim
