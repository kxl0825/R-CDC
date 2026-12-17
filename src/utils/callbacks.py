import os
from src.config import Config
from lightning.pytorch import callbacks as pl_callbacks
from typing import List
from rich.console import Console
from lightning.pytorch.callbacks import StochasticWeightAveraging

console = Console()


def get_callbacks(config: Config, stage: str) -> List[pl_callbacks.Callback]:
    """根据配置和阶段初始化 callbacks。"""
    callbacks = []
    checkpoint_dir = os.path.join(config.run_dir, config.run_name, "checkpoints")

    # (!!) 关键: SFT 和 RLHF 监控不同的指标 (!!)
    if stage == 'sft':
        # SFT 阶段, 我们关心验证集 AUROC
        # (!!) (!!) 修复: 使用下划线 ( _ ) 来匹配 sft_module.py 中的 self.log() (!!) (!!)
        monitor_metric = "val_auroc_video"
        mode = "max"
        # (!!) 文件名格式现在也会自动使用下划线 (!!)
        filename = f"sft-best-{{epoch:02d}}-{{{monitor_metric}:.4f}}"
    else:  # rlhf
        # RLHF 阶段, 我们也应该关心 val_auroc
        # (!!) (!!) 修复: 使用下划线 ( _ ) (!!) (!!)
        # (假设 sft_module.py 也会记录 "val_auroc_video")
        monitor_metric = "val_auroc_video" # (!!) 确保 sft_module.py 记录了这个指标
        mode = "max"
        # (!!) 文件名格式现在也会自动使用下划线 (!!)
        filename = f"rlhf-best-{{epoch:02d}}-{{{monitor_metric}:.4f}}"
        # (或者, 如果你更关心 DPO 损失, 可以改为 'rl/loss', 'min' 模式)

    checkpoint_callback = pl_callbacks.ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=filename, # 这里使用上面定义的 filename 变量
        monitor=monitor_metric, # 这里使用上面定义的 monitor_metric 变量
        mode=mode,
        save_top_k=3,
        save_last=True
    )
    callbacks.append(checkpoint_callback)
    console.print(f"--- [Callbacks] ModelCheckpoint 已启用, 监控: {monitor_metric} ({mode}) ---", style="dim")

    # 2. Learning Rate Monitor
    callbacks.append(pl_callbacks.LearningRateMonitor(logging_interval="step"))

    # 3. Rich Progress Bar
    callbacks.append(pl_callbacks.RichProgressBar())


    return callbacks

