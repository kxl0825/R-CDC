# src/dataset/deepfake.py (R-ODC 完整适配版)

import os
from functools import partial
from typing import Callable, Dict, List, Optional, Union

import h5py
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

# (新增) 导入 transformers 处理器
try:
    from transformers import AutoProcessor
except ImportError:
    print("错误：请安装 transformers 库: pip install transformers")
    exit()

from src.config import Config
from src.utils import logger
from src.utils.logger import print 
from .base import BaseDataModule, BaseDataset, init_augmentations 

ImageFile.LOAD_TRUNCATED_IMAGES = True 

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# +++ H5 Deepfake Dataset (R-ODC 专用) +++
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class H5DeepfakeDataset(BaseDataset):
    """
    R-ODC 专用 Dataset。
    1. 负责从 H5 读取图像。
    2. 使用 CLIP Processor 将图像转换为标准输入张量 (Pixel Values)。
    3. 解析 Metadata (Video/Source)，用于分析 D_id 和 D_art 的物理正交性。
    """

    def __init__(
            self,
            h5_path: str,
            txt_files: list[str],
            preprocess: Optional[Callable] = None, # (核心) 接收 VFM Processor
            augmentations: Optional[Callable] = None, 
            shuffle: bool = False, 
            binary: bool = True, 
            limit_files: Optional[int] = None, 
    ):
        # 1. 从 txt 文件中读取 keys
        logger.print_info(f"开始从 {len(txt_files)} 个 txt 文件加载 keys，目标 H5: {h5_path}")
        keys = []
        skipped_count = 0
        
        for file_path in set(txt_files):
            try:
                with open(file_path, "r") as f:
                    paths_in_file = f.readlines()
                    # 移除前缀并清洗
                    current_keys = [p.strip().replace("datasets/", "") for p in paths_in_file if p.strip()]
                    keys.extend(current_keys)
            except FileNotFoundError:
                logger.print_warning(f"TXT 文件未找到，已跳过: {file_path}")
                skipped_count += 1
                continue
            except Exception as e:
                logger.print_error(f"读取 TXT 文件时出错 {file_path}: {e}")
                skipped_count += 1
                continue

        if skipped_count > 0:
            logger.print_warning(f"共跳过 {skipped_count} 个无法读取的 txt 文件。")

        if not keys:
            raise ValueError(f"错误：未能加载任何有效的 keys: {txt_files}")

        # 去重并排序
        keys = sorted(list(set(keys)))
        logger.print_info(f"加载了 {len(keys)} 个唯一的 keys。")

        # 限制数量
        if limit_files is not None and limit_files > 0:
            if shuffle:
                np.random.RandomState(42).shuffle(keys)
            keys = keys[:limit_files]
            logger.print_info(f"限制后的 keys 数量: {len(keys)}")

        # 2. 解析标签 (Label Parsing)
        if binary:
            self.label2name = {0: "real", 1: "fake"}
        else:
            raise NotImplementedError("R-CDC 目前仅支持二分类 (binary=True)")

        valid_keys = []
        valid_labels = []
        parse_errors = 0
        
        for key in tqdm(keys, desc="解析标签"):
            try:
                parts = key.split('/')
                if len(parts) < 3: 
                    parse_errors += 1
                    continue
                
                source_str = parts[-3]
                # 包含 "real" 为 0，否则为 1 (Fake)
                label = 0 if "real" in source_str.lower() else 1
                
                valid_keys.append(key)
                valid_labels.append(label)
            except:
                parse_errors += 1
                continue

        if parse_errors > 0:
            logger.print_warning(f"解析标签时跳过了 {parse_errors} 个 keys。")

        self.keys = valid_keys
        self.labels = valid_labels

        if not self.keys:
            raise ValueError("没有剩余的有效 keys。")

        # 3. 初始化父类
        super().__init__(
            files=self.keys, 
            labels=self.labels,
            preprocess=None, # 父类不处理预处理
            augmentations=augmentations, 
            shuffle=shuffle 
        )

        self.h5_path = h5_path
        self.h5_file = None
        # Check readability now. DataLoader workers open their own handles on demand.
        self._open_h5()
        self.close_h5()

        # (核心) 保存 CLIP Processor
        self.vfm_preprocess = preprocess
        if self.vfm_preprocess is None:
            logger.print_warning("警告：未提供 VFM 预处理器。R-CDC 模型将无法获得正确输入！")

        # 4. 构建 Source 映射 (用于 R-ODC 物理分析)
        self.source2uid_map = self._build_source2uid(self.files)

    def _open_h5(self):
        if not os.path.exists(self.h5_path):
            raise FileNotFoundError(f"H5 文件未找到: {self.h5_path}")
        try:
            self.h5_file = h5py.File(self.h5_path, 'r', swmr=True)
            # logger.print_info(f"成功打开 H5: {self.h5_path}")
        except Exception as e:
            self.h5_file = None
            raise IOError(f"无法打开 H5 文件: {e}")

    def _ensure_h5_open(self):
        if self.h5_file is None:
            self._open_h5()

    def _build_source2uid(self, keys: list[str]) -> dict[str, int]:
        """构建 Source -> ID 映射，用于分析 D_art 是否对特定攻击类型敏感"""
        sources = []
        for key in keys:
            try:
                sources.append(key.split("/")[-3])
            except: pass
        
        unique_sources = sorted(list(set(sources)))
        real_sources = [s for s in unique_sources if "real" in s.lower()]
        fake_sources = [s for s in unique_sources if "real" not in s.lower()]

        source2uid = {s: 0 for s in real_sources} # All Real sources -> ID 0
        for i, s in enumerate(fake_sources, start=1):
            source2uid[s] = i
        
        return source2uid

    def __len__(self):
        return len(self.files)

    # def __getitem__(self, idx: int) -> Dict:
    #     """
    #     R-ODC 数据流入口。
    #     返回: Image Tensor (CLIP Input), Label, Metadata
    #     """
    #     self._ensure_h5_open()
    #     key = self.files[idx]
    #     label = self.labels[idx]

    #     # --- 1. 读取图像 ---
    #     try:
    #         image_array = self.h5_file[key][()]
    #         if image_array.ndim == 2: # Grayscale
    #             image = Image.fromarray(image_array).convert("RGB")
    #         else:
    #             image = Image.fromarray(image_array).convert("RGB")
    #     except Exception as e:
    #         return self._get_error_placeholder(idx, key, "READ_ERROR")

    #     # --- 2. 增强 (Augmentations) ---
    #     # R-ODC Phase 1 依赖重构，建议仅使用几何变换，避免破坏残差结构
    #     image_to_process = image
    #     if self.augmentations is not None:
    #         try:
    #             image_to_process = self.augmentations(image)
    #         except Exception as e:
    #             logger.print_warning(f"增强失败 ({key}): {e}")

    #     # --- 3. VFM Preprocessing (关键) ---
    #     # 使用传入的 CLIP Processor 将图像转为 Tensor
    #     if self.vfm_preprocess is not None:
    #         try:
    #             # return_tensors="pt" -> [1, 3, 224, 224]
    #             processed = self.vfm_preprocess(
    #                 images=image_to_process, 
    #                 return_tensors="pt"
    #             )
    #             image_tensor = processed['pixel_values'].squeeze(0) # -> [3, 224, 224]
    #         except Exception as e:
    #             logger.print_error(f"预处理失败 ({key}): {e}")
    #             return self._get_error_placeholder(idx, key, "PREPROCESS_ERROR")
    #     else:
    #         return self._get_error_placeholder(idx, key, "MISSING_PROCESSOR")

    #     # --- 4. Metadata 解析 (用于验证 D_id 和 D_art) ---
    #     try:
    #         parts = key.split('/')
    #         source_str = parts[-3]
    #         video_part = parts[-2]
    #         # 尝试解析 Identity ID (通常在视频名中，如 001_002)
    #         identity = video_part.split("_")[1] if "_" in video_part else video_part
    #         source_uid = self.source2uid_map.get(source_str, -1)
    #     except:
    #         identity, source_uid = "unknown", -1

    #     return {
    #         "idx": idx,
    #         "image": image_tensor,     # [3, 224, 224] -> 输入到 E(x)
    #         "label": label,            # 0/1 -> 用于 Phase 1 的 Masking
    #         "path": key,
    #         "identity": identity,      # 用于验证 D_id (身份一致性)
    #         "source": source_uid,      # 用于验证 D_art (伪影一致性)
    #         "video": video_part
    #     }

    def __getitem__(self, idx: int) -> Dict:
        """
        R-ODC 数据流入口。
        返回: Image Tensor (CLIP Input), Label, Metadata
        """
        self._ensure_h5_open()
        key = self.files[idx]
        label = self.labels[idx]

        # --- 1. 读取图像 ---
        try:
            image_array = self.h5_file[key][()]
            if image_array.ndim == 2: # Grayscale
                image = Image.fromarray(image_array).convert("RGB")
            else:
                image = Image.fromarray(image_array).convert("RGB")
        except Exception as e:
            return self._get_error_placeholder(idx, key, "READ_ERROR")

        # --- 2. 增强 (Augmentations) ---
        # 训练时：augmentations 可能会返回 Tensor (包含 Normalize + RandomErasing)
        # 验证时：augmentations 可能会返回 PIL Image (或者为 None)
        image_to_process = image
        if self.augmentations is not None:
            try:
                image_to_process = self.augmentations(image)
            except Exception as e:
                logger.print_warning(f"增强失败 ({key}): {e}")
                # 如果增强失败，回退到原始图片
                image_to_process = image

        # --- 3. VFM Preprocessing (智能逻辑) ---
        image_tensor = None
        
        # [逻辑分支 A]: 如果已经是 Tensor (说明训练集增强已生效，且包含了归一化)
        # 直接使用，跳过 Processor 防止二次归一化报错
        if isinstance(image_to_process, torch.Tensor):
            image_tensor = image_to_process
            
        # [逻辑分支 B]: 如果还是 PIL (说明是验证集，或者增强未转 Tensor)
        # 使用传入的 CLIP Processor 进行标准的转 Tensor 和归一化
        elif self.vfm_preprocess is not None:
            try:
                processed = self.vfm_preprocess(
                    images=image_to_process, 
                    return_tensors="pt"
                )
                image_tensor = processed['pixel_values'].squeeze(0) # -> [3, 224, 224]
            except Exception as e:
                logger.print_error(f"预处理失败 ({key}): {e}")
                return self._get_error_placeholder(idx, key, "PREPROCESS_ERROR")
        
        # [逻辑分支 C]: 既不是 Tensor 又没有 Processor -> 无法处理
        else:
            return self._get_error_placeholder(idx, key, "MISSING_PROCESSOR")

        # --- 4. Metadata 解析 (用于验证 D_id 和 D_art) ---
        try:
            parts = key.split('/')
            source_str = parts[-3]
            video_part = parts[-2]
            # 尝试解析 Identity ID (通常在视频名中，如 001_002)
            identity = video_part.split("_")[1] if "_" in video_part else video_part
            source_uid = self.source2uid_map.get(source_str, -1)
        except:
            identity, source_uid = "unknown", -1

        return {
            "idx": idx,
            "image": image_tensor,     # [3, 224, 224] -> 输入到 E(x)
            "label": label,            # 0/1 -> 用于 Phase 1 的 Masking
            "path": key,
            "identity": identity,      # 用于验证 D_id (身份一致性)
            "source": source_uid,      # 用于验证 D_art (伪影一致性)
            "video": video_part
        }

    def _get_error_placeholder(self, idx, key, error_type):
        placeholder = torch.zeros(3, 224, 224)
        # 尝试匹配 processor 的尺寸
        if self.vfm_preprocess:
            try:
                # 兼容不同 transformer 版本的 size 获取方式
                size_conf = getattr(self.vfm_preprocess, "size", {})
                if "shortest_edge" in size_conf:
                    s = size_conf["shortest_edge"]
                    placeholder = torch.zeros(3, s, s)
            except: pass

        return {
            "idx": idx, "image": placeholder, "label": -1,
            "path": f"error::{key}::{error_type}",
            "identity": "error", "source": -1, "video": "error"
        }

    def close_h5(self):
        if self.h5_file is not None:
            try:
                self.h5_file.close()
                self.h5_file = None
            except: pass

    def __del__(self):
        self.close_h5()
        
    def print_statistics(self):
        """Report loaded frames and distinct video paths by class."""
        videos_by_label = {label: set() for label in self.get_class_names()}
        frames_by_label = {label: 0 for label in videos_by_label}
        for key, label in zip(self.files, self.labels):
            frames_by_label[label] += 1
            videos_by_label[label].add(self.get_video_path(key))
        video_count = len(set().union(*videos_by_label.values()))
        logger.print(f"Frames: {len(self.files):,} | Videos: {video_count:,}")
        for label, name in self.get_class_names().items():
            logger.print(
                f"  {name}: {frames_by_label[label]:,} frames | "
                f"{len(videos_by_label[label]):,} videos"
            )
    
    def get_video_path(self, key):
        return key.rsplit("/", 1)[0]
    
    def get_dataset_from_file(self, key):
        try: return key.split("/")[-4]
        except: return "unknown"


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# +++ H5 DataModule (R-ODC Config Adapter) +++
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class CombinedTestDataset(ConcatDataset):
    """Expose the global indices and video paths used by test reporting."""

    def __init__(self, datasets: dict[str, H5DeepfakeDataset]):
        super().__init__(list(datasets.values()))
        self.files = [
            f"{name}/{key}"
            for name, dataset in datasets.items()
            for key in dataset.files
        ]
        self.video_ids = [key.replace("\\", "/").rsplit("/", 1)[0] for key in self.files]

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        return {**sample, "idx": idx}

    def close_h5(self):
        for dataset in self.datasets:
            dataset.close_h5()


class H5DeepfakeDataModule(BaseDataModule):
    """
    负责加载 VFM Processor 并构建 WeightedRandomSampler。
    确保 Phase 1 训练时，D_art 能看到足够的 Fake 样本。
    """

    def __init__(self, config: Config): # [修改] 不再需要单独传 vfm_model_name
        super().__init__(config)
        
        self.processor = None
        self.image_size = 224 

        # [修改] 移除硬编码，从 Config 读取 VFM 路径
        # 假设 config.yaml 中有 pretrained_model_path: "path/to/clip"
        model_path = getattr(config, 'pretrained_model_path', None)
        
        if model_path is None:
            logger.print_warning("Config 缺少 'pretrained_model_path'。尝试使用默认值 (可能需联网)...")
            model_path = "openai/clip-vit-large-patch14"

        logger.print_info(f"正在加载 R-CDC 的 VFM Processor: {model_path}")
        
        try:
            # 加载 CLIP Processor
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=os.path.exists(model_path) # 如果路径存在则强制本地
            )
            logger.print_info("Processor 加载成功。")
        except Exception as e:
            logger.print_error(f"加载 Processor 失败: {e}")
            raise RuntimeError(f"Critical: 无法加载 VFM Processor ({model_path})")

        # 尝试推断 Image Size (用于 Augmentation)
        try:
            # 兼容不同版本的 transformers (image_processor vs feature_extractor)
            if hasattr(self.processor, 'image_processor'):
                size_conf = self.processor.image_processor.size
            elif hasattr(self.processor, 'feature_extractor'):
                size_conf = self.processor.feature_extractor.size
            else:
                size_conf = {}
            
            if isinstance(size_conf, dict):
                # CLIP 通常用 shortest_edge
                self.image_size = size_conf.get('shortest_edge', 
                                              size_conf.get('height', 224))
            elif isinstance(size_conf, int):
                self.image_size = size_conf
            
            logger.print_info(f"自动推断输入尺寸: {self.image_size}x{self.image_size}")
        except:
            logger.print_warning(f"无法推断尺寸，使用默认值: {self.image_size}")

    # def setup(self, stage: Optional[str] = None):
    #     # 初始化增强器 (适配推断出的尺寸)
    #     augmentations_train = init_augmentations(self.image_size, train=True)
    #     augmentations_val = init_augmentations(self.image_size, train=False)

    #     # 构建 Dataset (传入 self.processor)
    #     if stage == "fit" or stage is None:
    #         logger.print("[blue]Setting up Train Dataset...")
    #         self.train_dataset = H5DeepfakeDataset(
    #             h5_path=self.config.trn_h5_path,
    #             txt_files=self.config.trn_files,
                
    #             preprocess=self.processor, # Direct call to CLIP processor
                
    #             augmentations=augmentations_train,
    #             shuffle=True,
    #             binary=self.config.binary_labels,
    #             limit_files=self.config.limit_trn_files
    #         )
    #         self.train_dataset.print_statistics()
            
    #         logger.print("[blue]Setting up Val Dataset...")
    #         self.val_dataset = H5DeepfakeDataset(
    #             h5_path=self.config.val_h5_path,
    #             txt_files=self.config.val_files,
    #             preprocess=self.processor,
    #             augmentations=augmentations_val,
    #             shuffle=False,
    #             binary=self.config.binary_labels,
    #             limit_files=self.config.limit_val_files
    #         )
    #         self.val_dataset.print_statistics()

    #     if stage == "test" or stage is None:
    #         logger.print("[blue]Setting up Test Dataset...")
    #         # 解析测试文件列表
    #         txt_list = []
    #         if isinstance(self.config.tst_files, dict):
    #             for _, files in self.config.tst_files.items():
    #                 if isinstance(files, list): txt_list.extend(files)
    #         elif isinstance(self.config.tst_files, list):
    #             txt_list = self.config.tst_files
            
    #         if txt_list:
    #             self.test_dataset = H5DeepfakeDataset(
    #                 h5_path=self.config.tst_h5_path,
    #                 txt_files=list(set(txt_list)),
    #                 preprocess=self.processor,
    #                 augmentations=augmentations_val,
    #                 shuffle=False,
    #                 binary=self.config.binary_labels,
    #                 limit_files=self.config.limit_tst_files
    #             )
    #             self.test_dataset.print_statistics()
    #         else:
    #             self.test_dataset = None

    def setup(self, stage: Optional[str] = None):
        # [修改点 1] 获取当前的训练阶段 (默认为 phase1)
        # 假设 config.yaml 里有 phase: "phase1" 或 "phase2"
        current_phase = getattr(self.config, 'phase', 'phase1')
        
        # [修改点 2] 确定增强模式
        if 'phase2' in str(current_phase).lower():
            train_mode = 'phase2_train'
        else:
            train_mode = 'phase1_train'

        # [修改点 3] 初始化增强器 (传入 mode 字符串而非 bool)
        augmentations_train = init_augmentations(self.image_size, mode=train_mode)
        augmentations_val = init_augmentations(self.image_size, mode='val')

        # 构建 Dataset (保持不变)
        if stage == "fit" or stage is None:
            logger.print("[blue]Setting up Train Dataset...")
            self.train_dataset = H5DeepfakeDataset(
                h5_path=self.config.trn_h5_path,
                txt_files=self.config.trn_files,
                
                preprocess=self.processor, 
                
                # 传入根据阶段选定的增强
                augmentations=augmentations_train,
                shuffle=True,
                binary=self.config.binary_labels,
                limit_files=self.config.limit_trn_files
            )
            self.train_dataset.print_statistics()
            
            logger.print("[blue]Setting up Val Dataset...")
            self.val_dataset = H5DeepfakeDataset(
                h5_path=self.config.val_h5_path,
                txt_files=self.config.val_files,
                preprocess=self.processor,
                augmentations=augmentations_val, # 使用 val 模式
                shuffle=False,
                binary=self.config.binary_labels,
                limit_files=self.config.limit_val_files
            )
            self.val_dataset.print_statistics()

        if stage == "test" or stage is None:
            logger.print("[blue]Setting up Test Dataset...")
            self.test_dataset = self._build_test_dataset(augmentations_val)

    def _build_test_dataset(self, augmentations):
        h5_paths = self.config.tst_h5_path
        split_files = self.config.tst_files
        if isinstance(h5_paths, str):
            files = [path for paths in split_files.values() for path in paths]
            return self._load_test_dataset(h5_paths, files, augmentations) if files else None

        if not h5_paths or h5_paths.keys() != split_files.keys():
            raise ValueError("tst_h5_path and tst_files must have the same dataset names.")
        if any(not paths for paths in split_files.values()):
            raise ValueError("Each test dataset must have at least one TXT split file.")

        datasets = {}
        try:
            for name, h5_path in h5_paths.items():
                logger.print(f"Test dataset: {name}")
                datasets[name] = self._load_test_dataset(h5_path, split_files[name], augmentations)
            return CombinedTestDataset(datasets)
        except Exception:
            for dataset in datasets.values():
                dataset.close_h5()
            raise

    def _load_test_dataset(self, h5_path, split_files, augmentations):
        dataset = H5DeepfakeDataset(
            h5_path=h5_path,
            txt_files=list(dict.fromkeys(split_files)),
            preprocess=self.processor,
            augmentations=augmentations,
            shuffle=False,
            binary=self.config.binary_labels,
            limit_files=self.config.limit_tst_files,
        )
        dataset.print_statistics()
        return dataset

    def train_dataloader(self):
        """
        R-ODC 核心组件: WeightedRandomSampler
        Phase 1 (Structure Learning) 需要 D_art 看到足够的 Fake 残差。
        如果数据集极度不平衡 (e.g. 10:1)，D_art 会欠拟合。
        Sampler 强制 1:1 的 Batch 输入，保证了 Competition 的公平性。
        """
        if not hasattr(self, 'train_dataset') or self.train_dataset is None:
            return None
        
        # 1. 计算权重
        targets = np.array(self.train_dataset.labels)
        class_counts = np.bincount(targets)
        
        sampler = None
        shuffle = True

        # 检查是否包含 Real 和 Fake 两类
        if len(class_counts) >= 2 and np.all(class_counts > 0):
            weight_real = 1.0 / class_counts[0]
            weight_fake = 1.0 / class_counts[1]
            
            samples_weights = np.zeros_like(targets, dtype=np.float64)
            samples_weights[targets == 0] = weight_real
            samples_weights[targets == 1] = weight_fake
            
            # Replacement=True 是核心：允许重复采样稀有类
            sampler = WeightedRandomSampler(
                weights=torch.from_numpy(samples_weights),
                num_samples=len(samples_weights),
                replacement=True 
            )
            shuffle = False # Sampler 和 Shuffle 互斥
            logger.print_info(f"R-CDC 平衡采样已激活 (Real: {class_counts[0]}, Fake: {class_counts[1]})")
        else:
            logger.print_warning("单一类别数据，跳过平衡采样。")
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.mini_batch_size,
            num_workers=self.config.num_workers,
            sampler=sampler, 
            shuffle=shuffle, # 如果有 sampler 则为 False
            pin_memory=True,
            persistent_workers=True if self.config.num_workers > 0 else False,
            prefetch_factor=2 if self.config.num_workers > 0 else None
        )

    def val_dataloader(self):
        if not self.val_dataset: return None
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.mini_batch_size,
            num_workers=self.config.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=True if self.config.num_workers > 0 else False
        )

    def test_dataloader(self):
        if not self.test_dataset: return None
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.mini_batch_size,
            num_workers=self.config.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=True if self.config.num_workers > 0 else False
        )

    def teardown(self, stage: Optional[str] = None):
        logger.print_info(f"Cleaning up DataModule resources (stage: {stage})...")
        for dset_name in ['train_dataset', 'val_dataset', 'test_dataset']:
            if hasattr(self, dset_name):
                dset = getattr(self, dset_name)
                if dset and hasattr(dset, 'close_h5'):
                    dset.close_h5()
