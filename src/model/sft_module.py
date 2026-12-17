# src/model/sft_module.py

import os
import torch
import torch.optim as optim
import lightning.pytorch as pl
import torch.nn.functional as F
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Literal
import sklearn.metrics as M

# 显式导入 loggers 别名
import lightning.pytorch.loggers as pl_loggers

# --- Imports ---
from src.config import Config

from src.model.core_model import RCDCNet
from src.losses.rcdc_loss import RCDCLoss


# 工具
from src.utils.metrics import OutputsForMetrics, Batch, compute_across_videos, calculate_eer

# 简易 Logger 兜底
try:
    from src.utils import logger
except ImportError:
    class PrintLogger:
        def print_info(self, msg): print(f"INFO: {msg}")
        def print_success(self, msg): print(f"SUCCESS: {msg}")
        def print_warning(self, msg): print(f"WARNING: {msg}")
        def print_error(self, msg): print(f"ERROR: {msg}")
    logger = PrintLogger()


class SFTModule(pl.LightningModule):
    """
    R-ODC LightningModule (Patch-wise 适配版)
    完全继承 Global Feature 版本的架构逻辑与诊断报告风格。
    """

    def __init__(self, config: Config, verbose: bool = False):
        super().__init__()
        self.config = config
        self.save_hyperparameters(config.model_dump())

        # 1. 初始化 R-ODC 核心模型 (Patch-wise)
        self.model = RCDCNet(config, verbose=verbose)
        
        # 2. 初始化 R-ODC 损失函数 (支持标签广播)
        self.criterion = RCDCLoss(config)

        # 3. 启用自动优化
        self.automatic_optimization = True

        # 4. 指标收集器
        self.train_step_outputs = OutputsForMetrics()
        self.val_step_outputs = OutputsForMetrics()
        self.test_step_outputs = OutputsForMetrics()
        
    def forward(self, images):
        return self.model(images, return_loss_components=False)

    def get_batch(self, batch: dict) -> Batch:
        return Batch(
            images=batch.get('image'),
            labels=batch.get('label'),
            idx=batch.get('idx'),
            paths=batch.get('path'),        
            video_ids=batch.get('video')    
        )

    # =========================================================================
    #  R-ODC 动态冻结调度 (完全仿照 Global 版)
    # =========================================================================
    def on_train_epoch_start(self):
        phase2_start = getattr(self.config, 'phase2_start_epoch', 5)
        current = self.current_epoch
        
        if current < phase2_start:
            self.model.extractor.eval()
            for param in self.model.extractor.parameters():
                param.requires_grad = False
            if current == 0:
                logger.print_info(f"🔒 [Epoch {current}] Phase 1: Extractor FULLY FROZEN.")
                
        elif current == phase2_start:
            logger.print_info(f"⚡ [Epoch {current}] Phase 2 Transition Triggered!")
            self.model.extractor.train()
            trainable_count = 0
            for name, param in self.model.extractor.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
                    trainable_count += 1
                else:
                    param.requires_grad = False 
            logger.print_success(f"   -> Model Unfrozen: {trainable_count} LoRA params active.")

            if hasattr(self.trainer.datamodule, 'train_dataset'):
                from src.dataset.base import init_augmentations 
                new_augs = init_augmentations(image_size=self.config.image_size, mode='phase2_train')
                self.trainer.datamodule.train_dataset.augmentations = new_augs
                logger.print_success(f"   -> Data Augmentation: Switched to PHASE 2 (Blur/Jitter/JPEG).")
            
            logger.print_success(f"   -> Learning Rate: Following scheduler.")
        else:
            self.model.extractor.train()

    # =========================================================================
    #  Training Loop (增加 loss_push 等日志记录)
    # =========================================================================
    def training_step(self, batch, batch_idx):
        batch_obj = self.get_batch(batch)
        images, labels, idx = batch_obj.images, batch_obj.labels, batch_obj.idx
        
        components = self.model(images, return_loss_components=True)
        loss_dict = self.criterion(components, labels, self.current_epoch)
        loss = loss_dict["loss"]
        
        # 记录日志 (增加 Patch-wise 特有的物理损失)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss_id", loss_dict["loss_id"], on_epoch=True)
        self.log("train/loss_push", loss_dict["loss_push"], on_epoch=True)
        self.log("train/loss_cls", loss_dict["loss_cls"], on_epoch=True)
        self.log("train/phase", float(loss_dict["phase"]), on_epoch=True)

        # 实时监控能量指标 (Patch 平均值)
        with torch.no_grad():
            energies = components["energies"] # [B, 2]
            real_mask, fake_mask = (labels == 0).view(-1), (labels == 1).view(-1)
            
            if real_mask.any():
                self.log("energy/real_E_delta", energies[real_mask, 0].mean(), on_step=True)
            if fake_mask.any():
                self.log("energy/fake_E_delta", energies[fake_mask, 0].mean(), on_step=True)
                self.log("energy/fake_E_noise", energies[fake_mask, 1].mean(), on_step=True)

            if batch_idx % 100 == 0:
                v_r_d = energies[real_mask, 0].mean().item() if real_mask.any() else -1.0
                v_f_d = energies[fake_mask, 0].mean().item() if fake_mask.any() else -1.0
                phase_str = "Phase 1" if loss_dict["phase"] == 1 else "Phase 2"
                logger.print_info(f"[Ep {self.current_epoch} | {phase_str}] Real_Δ: {v_r_d:.4f} | Fake_Δ: {v_f_d:.4f}")

        # 指标更新 (Top-K 聚合后的 Logits)
        probs_fake = torch.sigmoid(components["logits"])
        probs = torch.cat([1.0 - probs_fake, probs_fake], dim=1)
        self.train_step_outputs.update(labels, probs, idx)
        return loss

    def on_train_epoch_end(self):
        if self.logger is None or self._get_log_dir() is None: return
        dataset = self.trainer.datamodule.train_dataset
        self.log_all_metrics(self.train_step_outputs, "train", dataset)
        self.train_step_outputs.reset()

    # =========================================================================
    #  Validation Loop
    # =========================================================================
    def validation_step(self, batch, batch_idx):
        batch_obj = self.get_batch(batch)
        logits = self.model(batch_obj.images, return_loss_components=False)
        probs_fake = torch.sigmoid(logits)
        probs = torch.cat([1.0 - probs_fake, probs_fake], dim=1)
        self.val_step_outputs.update(batch_obj.labels, probs, batch_obj.idx)

    def on_validation_epoch_end(self):
        if self.logger is None or self._get_log_dir() is None: return
        dataset = self.trainer.datamodule.val_dataset
        if dataset is None: return

        try:
            outputs = self.val_step_outputs.compute()
            probs, labels, idx = outputs["probs"].numpy(), outputs["labels"].numpy(), outputs["idx"].numpy()
            files = [dataset.files[i] for i in idx]
            self._save_csv_report(files, labels, probs, "val_frame_predictions.csv")
            self._save_video_level_report(stage="val", files=files, probs=probs, labels=labels)
            self.log_all_metrics(self.val_step_outputs, "val", dataset)
        except Exception as e:
            logger.print_error(f"[val] 聚合失败: {e}")
        
        self.val_step_outputs.reset()

    # =========================================================================
    # Test loop
    # =========================================================================
    def on_test_epoch_start(self):
        self.test_step_outputs.reset()

    def test_step(self, batch, batch_idx):
        batch_obj = self.get_batch(batch)
        images = batch_obj.images
        probs_fake_orig = torch.sigmoid(self(images))
        probs_fake_flipped = torch.sigmoid(self(torch.flip(images, dims=[3])))
        probs_fake = (probs_fake_orig + probs_fake_flipped) / 2.0
        probs = torch.cat([1.0 - probs_fake, probs_fake], dim=1)
        self.test_step_outputs.update(batch_obj.labels, probs, batch_obj.idx)

    def on_test_epoch_end(self):
        if self.logger is None or self._get_log_dir() is None:
            return

        dataset = self.trainer.datamodule.test_dataset
        outputs = self.test_step_outputs.compute()
        labels = outputs["labels"].numpy()
        probs = outputs["probs"].numpy()
        idx = outputs["idx"].numpy()
        files = [dataset.files[i] for i in idx]
        video_ids = [dataset.video_ids[i] for i in idx] if hasattr(dataset, "video_ids") else None

        self._save_csv_report(files, labels, probs, "test_frame_predictions.csv")
        self._save_video_level_report(stage="test", files=files, probs=probs, labels=labels, video_ids=video_ids)
        self.log_all_metrics(self.test_step_outputs, "test", dataset)
        self.test_step_outputs.reset()

    # =========================================================================
    #  完全沿用 Global 版的 Helper Functions
    # =========================================================================
    def _save_csv_report(self, files, labels, probs, filename):
        num_classes = probs.shape[1]
        probs_df = {f"prob_class_{i}": np.round(probs[:, i], 4) for i in range(num_classes)}
        table = pd.DataFrame({"files": files, "labels": labels, "prediction": probs.argmax(axis=1), "score": probs[:, 1], **probs_df})
        save_path = os.path.join(self._get_log_dir(), filename)
        table.to_csv(save_path, index=False, float_format="%.4f")
        logger.print_info(f"CSV 已保存: {save_path}")

    def _save_video_level_report(self, stage, files, probs, labels, video_ids=None):
        logger.print_info(f"[{stage}] 正在聚合视频级报告...")
        if video_ids is None:
            video_ids = [f.replace("\\", "/").split('/')[-2] for f in files]
        df = pd.concat([pd.DataFrame({"video_id": video_ids, "label": labels}), 
                        pd.DataFrame(probs, columns=[f"prob_{i}" for i in range(self.config.num_classes)])], axis=1)
        video_df = df.groupby("video_id").agg({"label": "first", **{f"prob_{i}": "mean" for i in range(self.config.num_classes)}}).reset_index()
        video_df["prediction"] = video_df[[f"prob_{i}" for i in range(self.config.num_classes)]].values.argmax(axis=1)
        save_path = os.path.join(self._get_log_dir(), f"{stage}_video_predictions.csv")
        video_df.to_csv(save_path, index=False, float_format="%.6f")
        logger.print_success(f"[{stage}] 视频级报告保存至: {save_path}")

    def _get_log_dir(self) -> str:
        if self.logger and hasattr(self.logger, 'log_dir') and self.logger.log_dir: return self.logger.log_dir
        return os.path.join(self.config.run_dir, self.config.run_name, "csv_logs")

    def log_all_metrics(self, outputs_container, stage, dataset):
        try:
            outputs = outputs_container.compute()
            labels, probs, idx = outputs["labels"].numpy(), outputs["probs"].numpy(), outputs["idx"].numpy()
            files = [dataset.files[i] for i in idx] if labels is not None else None
            video_ids = [dataset.video_ids[i] for i in idx] if hasattr(dataset, "video_ids") else None
            video_probs, video_labels = compute_across_videos(
                files, probs, labels, method="topk", video_ids=video_ids
            ) if files else (None, None)
            self.log_metrics(probs, labels, stage, stage, "frame", dataset)
            self.log_metrics(video_probs, video_labels, stage, stage, "video", dataset)
        except Exception as e: logger.print_error(f"[{stage}] 指标失败: {e}")

    def log_metrics(self, probs, labels, stage, prefix, level, dataset):
        if labels is None or len(labels) == 0 or probs is None: return
        auroc, mAP, acc, eer = 0.5, 0.0, 0.0, 0.0
        try:
            scores, preds = probs[:, 1], probs.argmax(axis=1)
            if len(np.unique(labels)) > 1:
                auroc = M.roc_auc_score(labels, scores)
                mAP = M.average_precision_score(labels, scores)
            acc, eer = M.accuracy_score(labels, preds), calculate_eer(labels, scores)
        except Exception as e: logger.print_warning(f"Metrics 失败: {e}")
        for k, v in {f"{prefix}_auroc_{level}": auroc, f"{prefix}_mAP_{level}": mAP, f"{prefix}_acc_{level}": acc, f"{prefix}_eer_{level}": eer}.items():
            self.log(k, v, batch_size=len(labels), on_epoch=True)

    def configure_optimizers(self):
        base_lr = self.config.sft_learning_rate
        params = [
            {'params': self.model.extractor.parameters(), 'lr': base_lr * 0.1},
            {'params': list(self.model.dict_id.parameters()) + list(self.model.dict_art.parameters()) + list(self.model.classifier.parameters()), 'lr': base_lr}
        ]
        optimizer = optim.AdamW(params, weight_decay=self.config.weight_decay)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.max_epochs, eta_min=1e-6), "interval": "epoch"}}
