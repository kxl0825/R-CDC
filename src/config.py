# src/config.py

import os
import yaml
from enum import Enum
from typing import Literal, List, Dict, Optional, Union, Tuple
from pydantic import BaseModel as Validation
from pydantic import Field

# --- Enumerations ---
class Backbone(str, Enum):
    # 仅作为标识符，实际路径由 pretrained_model_path 控制
    CLIP_B_16 = "openai/clip-vit-base-patch16"
    CLIP_L_14 = "openai/clip-vit-large-patch14"

# --- PEFT Configuration (LoRA) ---
class LoraConfig(Validation):
    enabled: bool = True
    # 针对 CLIP Vision Model 的关键层
    target_modules: List[str] = Field(default_factory=lambda: ["q_proj", "v_proj"]) 
    rank: int = 16 # R-ODC 推荐 16
    alpha: int = 32  # 原来是32
    dropout: float = 0.1 # 原来是0.1
    bias: str = "none"

class PeftConfig(Validation):
    enabled: bool = True # 默认启用 LoRA
    lora: Optional[LoraConfig] = Field(default_factory=LoraConfig)

# --- Main Config Class ---
class Config(Validation, validate_assignment=True):
    # =========================================================
    # 1. Project & Run Basics
    # =========================================================
    project_name: str = "R-CDC"
    run_name: str = "exp_rodc_v1_baseline"
    run_dir: str = "runs/rodc"
    seed: int = 42
    
    num_classes: int = 2
    binary_labels: bool = True
    throw_exception_if_run_exists: bool = False
    
    # =========================================================
    # 2. Model Architecture (R-ODC)
    # =========================================================
    # [关键] 本地模型路径 (硬编码以适配你的环境)
    pretrained_model_path: str = "weights/clip-vit-large-patch14"
    
    backbone: str = Backbone.CLIP_L_14 
    peft: PeftConfig = Field(default_factory=PeftConfig)
    
    image_size: int = 224
    
    # 字典维度 (CLIP ViT-L 输出为 1024)
    feature_dim: int = Field(1024, description="Feature dimension for dictionary atoms")
    
    # [R-ODC Specific] 字典配置
    num_id_atoms: int = 512    # 身份字典大小 (D_id)
    num_art_atoms: int = 512   # 伪影字典大小 (D_art)
    ista_steps: int = 5        # 稀疏编码迭代步数 (Unrolled Steps)
    
    # 稀疏编码阈值 (Soft Thresholding Lambda)
    lambda_id: float = 0.05    # 控制 D_id 的稀疏度
    lambda_art: float = 0.05   # 控制 D_art 的稀疏度

    # =========================================================
    # 3. Training Strategy (Curriculum Learning)
    # =========================================================
    # 课程学习: Phase 1 (Structure) -> Phase 2 (Boundary)
    phase2_start_epoch: int = 5  # 前 5 个 Epoch 只训练字典重构，不训练分类器
    
    # 损失权重
    bce_weight: float = 2.0         # 分类损失权重 (仅在 Phase 2 生效)
    lambda_sparse_loss: float = 0.01 # L1 稀疏正则化权重 (Loss Term)
    lambda_ortho: float = 0.05
    silence_weight: float = 0.1

    top_k: int = 10

    push_margin: float = 2.0
    lambda_push: float = 0.5

    hpf_weight: float = 2.0      # 建议范围 [1.0, 3.0]

    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0

    focal_alpha: float = 0.5
    focal_gamma: float = 2.0
    
    

    # =========================================================
    # 4. Data Configuration (H5 Paths)
    # =========================================================
    # 你的硬编码路径
    trn_h5_path: str = "data/h5/train.h5"
    val_h5_path: str = "data/h5/val.h5"
    tst_h5_path: Union[str, Dict[str, str]] = "data/h5/test.h5"
    
    # TXT 文件列表 (通过 yaml 注入)
    trn_files: List[str] = Field(default_factory=list)
    val_files: List[str] = Field(default_factory=list)
    tst_files: Dict[str, List[str]] = Field(default_factory=dict) # 支持多数据集测试
    
    # 调试用限制
    limit_trn_files: Optional[int] = None
    limit_val_files: Optional[int] = None
    limit_tst_files: Optional[int] = None

    # =========================================================
    # 5. Trainer Configuration
    # =========================================================
    max_epochs: int = 30 # 建议 30-50 epoch
    batch_size: int = 32
    mini_batch_size: int = 32
    num_workers: int = 4
    
    # Optimizer
    sft_learning_rate: float = 1e-4 # 基础 LR
    weight_decay: float = 1e-4
    
    # System
    devices: Union[List[int], str, int] = [0]
    precision: str = "16-mixed" # 建议 "16-mixed" 以节省显存
    
    # --- [关键修复] Lightning Trainer Params (之前漏掉的部分) ---
    fast_dev_run: Union[int, bool] = False
    
    # Debug / Overfit
    overfit_batches: Union[int, float] = 0.0
    
    # Limits
    limit_train_batches: Optional[Union[int, float]] = 1.0
    limit_val_batches: Optional[Union[int, float]] = 1.0
    limit_test_batches: Optional[Union[int, float]] = 1.0
    
    # Reproducibility
    deterministic: Optional[bool] = None
    
    # Validation Check
    check_val_every_n_epoch: int = 1
    
    # Gradient Clipping
    gradient_clip_val: float = 1.0
    
    # Anomaly Detection
    detect_anomaly: bool = False

    # =========================================================
    # 6. Logging
    # =========================================================
    wandb: bool = False
    wandb_project_name: str = "R-CDC-Deepfake"
    wandb_tags: List[str] = Field(default_factory=list)

    use_mlp: bool = False


# --- Helper Functions ---

def load_config(path: str) -> Config:
    try:
        with open(path, "r", encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return Config(**config_dict)
    except Exception as e:
        print(f"Error loading config: {e}")
        raise

def save_config(config: Config, path: str):
    config_dir = os.path.dirname(path)
    if config_dir:
        os.makedirs(config_dir, exist_ok=True)
    config_dict = config.model_dump(mode='json')
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, sort_keys=False, default_flow_style=False, allow_unicode=True)

if __name__ == "__main__":
    CONFIG_DIR = "config"
    os.makedirs(CONFIG_DIR, exist_ok=True)
    print(f"--- Generating R-CDC config to {CONFIG_DIR}/ ---")
    try:
        default_config = Config()
        save_path = os.path.join(CONFIG_DIR, "rodc_default.yaml")
        save_config(default_config, save_path)
        print(f"✅ Generated: {save_path}")
    except Exception as e:
        print(f"❌ Failed to generate config: {e}")
