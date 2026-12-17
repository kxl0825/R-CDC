import torch.nn as nn

from src.config import Config
from src.utils import logger

# 引入核心组件
from src.modules.feature_extractor import LoRAFeatureExtractor
from src.modules.dictionary import DifferentiableISTALayer
from src.modules.classifier import EnergyClassifier

class RCDCNet(nn.Module):
    """
    Method: Residual-Driven Dictionary Competition (R-CDC)
    
    架构逻辑 (Feature Decomposition & Anomaly Localization):
    1. Feature Extraction: VFM 提取局部空间特征 F_patches = [B, N, D]
    2. Identity Stream (面部生理结构剥离): F -> D_id -> F_hat => Delta (生成稀疏残差)
    3. Artifact Stream (纯粹篡改痕迹竞争): Delta -> D_art -> Delta_hat => Noise (未解释噪声)
    4. Energy Decision (克服异常信号稀释): Top-K(Classifier(Delta, Noise)) -> 驱动全局稳健决策
    """
    def __init__(self, config: Config, verbose: bool = True):
        super().__init__()
        self.config = config
        
        # --- 1. 局部特征提取器 (Vision Foundation Model + PEFT) ---
        # 输出维度: [B, N, D] 
        self.extractor = LoRAFeatureExtractor(config)
        self.feature_dim = self.extractor.output_dim
        
        # --- 2. 身份解释流 (Identity Dictionary) ---
        # 负责重构正常生理结构
        self.dict_id = DifferentiableISTALayer(
            in_dim=self.feature_dim,
            num_atoms=config.num_id_atoms,
            steps=config.ista_steps,
            lambda_sparsity=config.lambda_id
        )
        
        # --- 3. 伪影解释流 (Artifact Dictionary) ---
        # 负责在残差空间中竞争并捕获篡改痕迹
        self.dict_art = DifferentiableISTALayer(
            in_dim=self.feature_dim,
            num_atoms=config.num_art_atoms,
            steps=config.ista_steps,
            lambda_sparsity=config.lambda_art
        )
        
        # --- 4. 能量判别器 (克服宏观同质化) ---
        # 动态聚焦最具判别力的局部线索 (Top-K)
        self.classifier = EnergyClassifier(top_k=getattr(config, 'top_k', 10))
        
        if verbose:
            self.print_architecture()

    def print_architecture(self):
        logger.print("\n🧱 [green bold]R-CDC (Patch-wise) Architecture Initialized:[/]")
        logger.print(f"  - Backbone: {self.config.backbone} (Dim: {self.feature_dim})")
        logger.print(f"  - Local Patches: {self.extractor.num_patches} spatial tokens per image")
        logger.print(f"  - Identity Dict (Physiological): {self.config.num_id_atoms} Atoms")
        logger.print(f"  - Artifact Dict (Anomaly Saliency): {self.config.num_art_atoms} Atoms")
        logger.print(f"  - Decision Phase: Top-{self.classifier.top_k} Logarithmic Energy")
        logger.print(f"  - ISTA Unrolling Steps: {self.config.ista_steps}")

    def forward(self, images, return_loss_components=False):
        """
        Args:
            images: [B, 3, 224, 224] 原始图像输入
            return_loss_components: (bool) 是否返回用于计算 Loss 的物理组件矩阵 (训练期开启)
        """
        
        # ==========================================================
        # Phase 1: 空间特征提取 (Spatial Feature Extraction)
        # ==========================================================
        # F 维度: [B, N, D]
        F = self.extractor(images)
        
        # ==========================================================
        # Phase 2: 面部生理结构剥离 (Physiological Structure Stripping)
        # ==========================================================
        # F_hat: 身份字典的重构结果 [B, N, D]
        # alpha_id: 稀疏激活系数 [B, N, Atoms]
        F_hat, alpha_id = self.dict_id(F)
        
        # 剥离生理结构，生成纯粹的残差空间
        Delta = F - F_hat
        
        # ==========================================================
        # Phase 3: 残差驱动竞争 (Residual-Driven Artifact Competition)
        # ==========================================================
        # Delta_hat: 伪影字典试图解释的篡改痕迹 [B, N, D]
        # alpha_art: 伪影稀疏激活系数 [B, N, Atoms]
        Delta_hat, alpha_art = self.dict_art(Delta)
        
        # 竞争后的未解释噪声
        Noise = Delta - Delta_hat
        
        # ==========================================================
        # Phase 4: 全局决策驱动 (Robust Global Decision via Energy)
        # ==========================================================
        # 正常前向传播：克服异常信号稀释，通过 Top-K 聚合局部能量
        # logits: [B, 1], energies: [B, 2] (用于监控平均能量)
        logits, energies = self.classifier(Delta, Noise, return_energies=True)
        
        if return_loss_components:
            return {
                "logits": logits,
                "energies": energies,
                "F": F.reshape(-1, self.feature_dim),
                "F_hat": F_hat.reshape(-1, self.feature_dim),
                "Delta": Delta.reshape(-1, self.feature_dim),
                "Delta_hat": Delta_hat.reshape(-1, self.feature_dim),
                "alpha_id": alpha_id.reshape(-1, self.config.num_id_atoms),
                "alpha_art": alpha_art.reshape(-1, self.config.num_art_atoms),
                "D_id_weight": self.dict_id.dictionary,
                "D_art_weight": self.dict_art.dictionary,
            }
        return logits


# Keep the original import available for existing callers.
RODCNet = RCDCNet
