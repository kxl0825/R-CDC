# src/utils/setup.py

import os
import random
import numpy as np
import torch
import lightning.pytorch as pl
import shutil
from src.config import Config
from rich.console import Console

console = Console()


def setup_environment(config: Config):
    """设置随机种子并准备运行目录。"""

    # 1. 设置随机种子
    pl.seed_everything(config.seed, workers=True)
    console.print(f"--- [Setup] 全局随机种子已设置为: {config.seed} ---", style="green")

    # 2. 准备运行目录
    run_path = os.path.join(config.run_dir, config.run_name)

    if os.path.exists(run_path):
        if config.throw_exception_if_run_exists:
            console.print(f"错误: 运行目录 {run_path} 已存在。", style="bold red")
            raise FileExistsError(f"Run directory {run_path} already exists.")
        else:
            console.print(f"警告: 运行目录 {run_path} 已存在。正在删除...", style="yellow")
            # (增加一个安全检查，防止误删根目录)
            if run_path == "/" or run_path == "." or len(run_path) < 5:
                raise ValueError("危险：试图删除一个不安全的目录。")
            shutil.rmtree(run_path)

    os.makedirs(run_path, exist_ok=True)
    os.makedirs(os.path.join(run_path, 'checkpoints'), exist_ok=True)
    console.print(f"--- [Setup] 运行目录已创建: {run_path} ---", style="green")