import torch
import numpy as np
import pandas as pd
import sklearn.metrics as M
from typing import List, Dict, Any, Optional, Tuple

class OutputsForMetrics:
    """
    用于收集每个 Step 的输出，以便在 Epoch 结束时计算指标。
    """
    def __init__(self):
        self.labels = []
        self.probs = []
        self.idx = []

    def reset(self):
        self.labels = []
        self.probs = []
        self.idx = []

    def update(self, labels: torch.Tensor, probs: torch.Tensor, idx: torch.Tensor):
        if labels.ndim > 1: labels = labels.view(-1)
        if idx.ndim > 1: idx = idx.view(-1)

        if probs.ndim == 1:
            probs = torch.stack([1.0 - probs, probs], dim=1)
        elif probs.shape[0] == 2 and probs.shape[1] == labels.shape[0] and probs.shape[0] != labels.shape[0]:
            probs = probs.transpose(0, 1)

        self.labels.append(labels.detach().cpu())
        self.probs.append(probs.detach().cpu())
        self.idx.append(idx.detach().cpu())

    def compute(self):
        if not self.labels:
            return {"labels": torch.tensor([]), "probs": torch.tensor([]), "idx": torch.tensor([])}
        try:
            return {
                "labels": torch.cat(self.labels, dim=0),
                "probs": torch.cat(self.probs, dim=0),
                "idx": torch.cat(self.idx, dim=0)
            }
        except RuntimeError as e:
            print(f"ERROR in OutputsForMetrics.compute(): {e}")
            return {"labels": torch.tensor([]), "probs": torch.tensor([]), "idx": torch.tensor([])}

class Batch:
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, idx: torch.Tensor, 
                 paths: Optional[List[str]] = None, video_ids: Optional[List[str]] = None):
        self.images = images
        self.labels = labels
        self.idx = idx
        self.paths = paths
        self.video_ids = video_ids

# =========================================================
# [修改重点] 支持多策略视频聚合
# =========================================================
def compute_across_videos(files: list, probs: np.ndarray, labels: np.ndarray, 
                          k_percent: float = 0.25, method: str = 'topk', *,
                          video_ids: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    聚合帧级分数为视频级分数。
    Args:
        method: 'topk' (用于判别评分) 或 'mean' (用于物理能量分析)
    """
    try:
        if video_ids is None:
            video_ids = [f.replace("\\", "/").split('/')[-2] for f in files]
    except:
        return None, None

    try:
        # 兼容 [N, 2] 和 [N] 形式的 probs
        score_val = probs[:, 1] if probs.ndim > 1 and probs.shape[1] >= 2 else probs

        df = pd.DataFrame({
            'video_id': video_ids,
            'label': labels,
            'score': score_val
        })

        if method == 'topk':
            def top_k_pooling(series):
                scores = series.values
                if len(scores) == 0: return 0.0
                scores = np.sort(scores)[::-1] # 降序
                k = max(1, int(np.ceil(len(scores) * k_percent)))
                return np.mean(scores[:k])
            agg_func = top_k_pooling
        else:
            agg_func = 'mean'

        video_df = df.groupby('video_id').agg({
            'label': 'first', 
            'score': agg_func
        }).reset_index()

        video_probs_score = video_df['score'].values
        # 转换为标准的 [N_videos, 2] 格式
        video_probs = np.stack([1.0 - video_probs_score, video_probs_score], axis=1)
        video_labels = video_df['label'].values

        return video_probs, video_labels
        
    except Exception as e:
        print(f"Error in compute_across_videos: {e}")
        return None, None

def calculate_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    计算等错误率 (EER)
    """
    if len(np.unique(labels)) < 2:
        return 0.5 # 无法计算时返回基准值
    try:
        fpr, tpr, thresholds = M.roc_curve(labels, scores, pos_label=1)
        fnr = 1 - tpr
        idx = np.nanargmin(np.absolute((fnr - fpr)))
        return float(fpr[idx])
    except:
        return 0.5
