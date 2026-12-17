# src/modules/dictionary.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class DifferentiableISTALayer(nn.Module):
    def __init__(self, in_dim: int, num_atoms: int, steps: int = 5, lambda_sparsity: float = 0.05):
        super().__init__()
        self.steps = steps
        self.lambda_sparsity = lambda_sparsity
        
        # 字典矩阵 D
        self.dictionary = nn.Parameter(torch.randn(in_dim, num_atoms))
        
        # 初始步长
        # [微调] 建议初始值设小一点，或者让它对特征模长自适应
        self.eta = nn.Parameter(torch.tensor(0.01)) 
        
        self._reset_parameters()

    def _reset_parameters(self):
        # 使用 Kaiming 初始化通常比纯 Randn 更容易收敛
        nn.init.kaiming_uniform_(self.dictionary, a=1)
        self.normalize()

    def normalize(self):
        with torch.no_grad():
            # [微调] 将 1e-8 改为 1e-6
            # 原因：你在 Config 里用了 precision="16-mixed"，1e-8 在半精度下容易产生数值下溢
            self.dictionary.div_(torch.norm(self.dictionary, dim=0, keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor):
        """
        现在支持：
        - 2D 输入: [Batch, Dim] (Global 模式)
        - 3D 输入: [Batch, N, Dim] (Patch 模式) <-- 推荐
        """
        self.normalize()
        D = self.dictionary
        
        # 1. 投影初始化
        alpha = torch.matmul(x, D) 
        
        # 2. 展开 ISTA 迭代
        # 这里的 eta 如果学习得太大，会导致 alpha 迅速变为 0 或 NaN
        # [建议] 在训练时监控 self.eta.item()
        for _ in range(self.steps):
            # 物理意义：计算当前稀疏码对应的重构误差
            recons_temp = torch.matmul(alpha, D.t())
            residual = x - recons_temp
            
            # 梯度下降步
            grad = torch.matmul(residual, D)
            
            # 这里的 eta 会被自动广播到 [B, N, Atoms]
            alpha = alpha + self.eta * grad
            
            # 软阈值 (Shrinkage)
            threshold = self.lambda_sparsity * self.eta
            alpha = torch.sign(alpha) * torch.max(torch.abs(alpha) - threshold, torch.zeros_like(alpha))
            
        # 3. 最终重构
        reconstruction = torch.matmul(alpha, D.t())
        
        return reconstruction, alpha