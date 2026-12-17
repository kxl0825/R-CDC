# src/modules/classifier.py

import torch
import torch.nn as nn

class EnergyClassifier(nn.Module):
    """
    [R-ODC Decision Module] 基于局部能量竞争与 Top-K 聚合的分类器
    
    职责:
    1. 计算每个 Patch 的 (E_delta, E_noise) 能量。
    2. 基于物理权重计算每个 Patch 的伪造得分。
    3. 通过 Top-K 聚合选择最可疑的局部块，生成整图 Logit。
    """
    def __init__(self, top_k: int = 10):
        super().__init__()
        self.top_k = top_k
        
        # 线性层: 针对每个 Patch 的 2 个输入 -> 1 个局部得分
        self.fc = nn.Linear(2, 1)
        
        self._init_physics_weights()

    def _init_physics_weights(self):
        """
        [物理初始化] 
        Logit = 1.0 * E_delta - 1.0 * E_noise + b
        使得初期输出符合物理直觉：残差大且被字典解释得好的块，得分更高。
        """
        with torch.no_grad():
            self.fc.weight.data = torch.tensor([[1.0, -1.0]])
            self.fc.bias.data.fill_(0.0)

    def _calc_log_energy(self, x):
        """
        计算对数能量。
        [关键修改]: 增加 dim=-1，确保在 3D Tensor [B, N, D] 模式下，
        计算的是每个单独 Patch 向量的模长。
        """
        # x shape: [B, N, D] or [B, D]
        energy = torch.norm(x, dim=-1, keepdim=True).pow(2)
        return torch.log(energy + 1e-6)

    def forward(self, Delta, Noise, return_energies=False):
        """
        Args:
            Delta: [B, N, D] 身份残差块
            Noise: [B, N, D] 最终噪声块
        Returns:
            final_logit: [B, 1] 整图伪造概率对数
        """
        # 1. 计算每个 Patch 的能量分量 [B, N, 1]
        E_delta = self._calc_log_energy(Delta)
        E_noise = self._calc_log_energy(Noise)
        
        # 2. 拼接能量特征 [B, N, 2]
        # PyTorch 的 nn.Linear 处理 3D Tensor 时，会自动作用在最后一个维度
        energy_features = torch.cat([E_delta, E_noise], dim=-1)
        
        # 3. 计算每个 Patch 的局部得分 [B, N, 1]
        patch_logits = self.fc(energy_features)
        
        # 4. 【核心逻辑】Top-K 聚合
        # 我们假设 Deepfake 篡改是局部的，所以只需要看“最假”的那些块
        # patch_logits: [B, N, 1] -> [B, N]
        patch_logits_flat = patch_logits.squeeze(-1)
        
        # 选出得分最高的 K 个 Patch
        topk_values, _ = torch.topk(patch_logits_flat, k=self.top_k, dim=1)
        
        # 对 Top-K 的得分取平均，作为整张图的 Logit
        final_logit = topk_values.mean(dim=1, keepdim=True) # [B, 1]
        
        if return_energies:
            # 返回平均能量用于日志监控
            avg_energies = energy_features.mean(dim=1) # [B, 2]
            return final_logit, avg_energies
            
        return final_logit