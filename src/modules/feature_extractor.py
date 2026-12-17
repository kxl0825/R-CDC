# src/modules/feature_extractor.py

import torch
import torch.nn as nn
# 导入我们刚刚修改过的 Patch-wise 版 CLIP Encoder
from src.encoders.clip_encoder import LoRAFeatureExtractor as CLIPBackbone
from src.config import Config

class LoRAFeatureExtractor(nn.Module):
    """
    [R-ODC Patch-wise 版] 特征提取封装层
    
    职责:
    1. 封装底层的 CLIPBackbone。
    2. 为 R-ODC 系统提供统一的局部特征接口。
    3. 提取空间 Patch Tokens [B, N, Dim]，用于细粒度伪影检测。
    """
    def __init__(self, config: Config):
        super().__init__()
        
        # 1. 实例化 Patch-wise 版 Backbone
        # 该 Backbone 现在输出维度为 [B, N, Feature_Dim]
        self.encoder = CLIPBackbone(config)
        
        # 获取单个 Patch 的特征维度 (例如 1024)
        self._output_dim = self.encoder.output_dim
        
        # [R-ODC 修改] 记录 Patch 数量，方便后续 core_model 进行维度转换
        self.num_patches = 256  # ViT-L/14 at 224x224 produces a 16x16 token grid.
        
    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224] 输入图片
            
        Returns:
            F_patches: [B, N, feature_dim] (局部特征块序列，已归一化)
            
        [关键修改]: 
        现在返回的是包含空间信息的 Patch 序列，而不是被稀释后的全局向量。
        """
        
        # 调用底层 Encoder 提取 Patch 特征
        # Shape: [B, N, Feature_Dim]
        F_patches = self.encoder(x)
        
        return F_patches

    @property
    def output_dim(self):
        """返回单个特征向量的维度"""
        return self._output_dim
