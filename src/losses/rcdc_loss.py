import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 数值稳定的二分类 Focal Loss
# ==========================================
class BinaryFocalLossWithLogits(nn.Module):
    """
    用于替代传统 BCE Loss，强迫模型关注“难分样本”(Hard Samples)。
    接收未经过 Sigmoid 的 logits 以保证数值稳定性。
    """
    def __init__(self, alpha=0.5, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  
        self.gamma = gamma  
        self.reduction = reduction

    def forward(self, logits, targets):
        # 1. 计算基础的 BCE Loss (保留每个样本的 loss 独立)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # 2. 计算模型预测的概率 p
        probs = torch.sigmoid(logits)
        
        # 3. 计算 p_t (模型对真实标签的预测概率)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        
        # 4. 计算 Focal Loss 的核心调节因子: (1 - p_t)^gamma
        modulating_factor = (1.0 - p_t) ** self.gamma
        
        # 5. 计算类别平衡权重 alpha_t
        alpha_weight = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        
        # 6. 最终的 Focal Loss
        focal_loss = alpha_weight * modulating_factor * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ==========================================
# R-CDC Loss 核心逻辑
# ==========================================
class RCDCLoss(nn.Module):
    """
    Patch-wise R-CDC loss with focal classification.
    """
    def __init__(self, config):
        super().__init__()
        self.phase2_start_epoch = getattr(config, 'phase2_start_epoch', 5)
        self.bce_weight = getattr(config, 'bce_weight', 1.0)
        self.lambda_sparse = getattr(config, 'lambda_sparse_loss', 0.01)
        self.silence_weight = getattr(config, 'silence_weight', 1.0) 
        self.lambda_ortho = getattr(config, 'lambda_ortho', 0.05)
        self.push_margin = getattr(config, 'push_margin', 2.5)
        self.lambda_push = getattr(config, 'lambda_push', 0.8)
        
        # --- [新增] 从 Config 读取 Focal Loss 参数 ---
        # 默认 alpha=0.5 (正负样本对等), gamma=2.0 (标准焦点聚焦)
        self.focal_alpha = getattr(config, 'focal_alpha', 0.5)
        self.focal_gamma = getattr(config, 'focal_gamma', 2.0)
        
        # 使用动态读取的参数初始化 Focal Loss
        self.bce_criterion = BinaryFocalLossWithLogits(
            alpha=self.focal_alpha, 
            gamma=self.focal_gamma
        )

    def forward(self, components: dict, targets: torch.Tensor, current_epoch: int):
        # 1. 数据解包
        F_feat = components["F"]
        F_hat = components["F_hat"]
        Delta = components["Delta"]
        Delta_hat = components["Delta_hat"]
        alpha_id = components["alpha_id"]
        alpha_art = components["alpha_art"]
        logits = components["logits"]
        D_id = components["D_id_weight"]   
        D_art = components["D_art_weight"] 
        
        # 2. 标签广播 (将 B 扩展至 B*N)
        B_total = F_feat.shape[0]
        B_real = targets.shape[0]
        num_patches = B_total // B_real
        targets_expanded = targets.repeat_interleave(num_patches).float().view(-1, 1)
        
        # 保持硬掩码
        mask_real = (targets_expanded == 0).float()
        mask_fake = (targets_expanded == 1).float()
        targets_cls = targets.float().view(-1, 1)

        # ==========================================
        # Part 1: Reconstruction Loss 
        # ==========================================
        sq_err_id = torch.sum((F_feat - F_hat)**2, dim=1, keepdim=True)
        loss_recon_id = torch.mean(sq_err_id * mask_real)
        
        sq_err_art = torch.sum((Delta - Delta_hat)**2, dim=1, keepdim=True)
        loss_recon_art = torch.mean(sq_err_art * mask_fake)

        # ==========================================
        # Part 2: Physics Constraints
        # ==========================================
        l1_art_for_real = torch.norm(alpha_art, p=1, dim=1, keepdim=True)
        loss_silence = torch.mean(l1_art_for_real * mask_real) * self.silence_weight

        D_id_norm = F.normalize(D_id, p=2, dim=0) 
        D_art_norm = F.normalize(D_art, p=2, dim=0)
        similarity = torch.matmul(D_id_norm.t(), D_art_norm)
        
        loss_ortho = torch.pow(torch.norm(similarity, p='fro'), 2) / (D_id.shape[1] * D_art.shape[1])
        loss_ortho = loss_ortho * self.lambda_ortho

        loss_push = torch.mean(F.relu(self.push_margin - sq_err_id) * mask_fake) * self.lambda_push

        loss_physics_total = loss_recon_id + loss_recon_art + loss_silence + loss_ortho + loss_push
        
        # ==========================================
        # Part 3: Sparsity & Classification 
        # ==========================================
        l1_id = torch.norm(alpha_id, p=1, dim=1).mean()
        l1_art = torch.norm(alpha_art, p=1, dim=1).mean()
        loss_sparse = (l1_id + l1_art) * self.lambda_sparse
        
        if current_epoch < self.phase2_start_epoch:
            loss_cls = torch.tensor(0.0, device=logits.device)
            current_bce_w = 0.0
            phase_indicator = 1.0
        else:
            loss_cls = self.bce_criterion(logits, targets_cls)
            current_bce_w = self.bce_weight
            phase_indicator = 2.0
            
        total_loss = loss_physics_total + loss_sparse + (current_bce_w * loss_cls)
        
        return {
            "loss": total_loss,
            "loss_id": loss_recon_id,
            "loss_art": loss_recon_art,
            "loss_silence": loss_silence,
            "loss_ortho": loss_ortho,
            "loss_push": loss_push,
            "loss_sparse": loss_sparse,
            "loss_cls": loss_cls,
            "phase": phase_indicator
        }
