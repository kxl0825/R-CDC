# # src/dataset/base.py

# from typing import Callable, Literal, Optional, Dict, List, Union
# import io
# import random
# import lightning as pl
# import numpy as np
# import torch
# from PIL import Image, ImageFilter
# from torch.utils.data import DataLoader, Dataset

# # 适配 torchvision 版本差异
# try:
#     from torchvision.transforms import v2 as T
# except ImportError:
#     from torchvision import transforms as T

# from src.config import Config
# from src.utils import logger
# # 使用自定义 print，保持日志风格统一
# from src.utils.logger import print 

# class BaseDataset(Dataset):
#     """
#     通用 Dataset 基类。
#     提供了基础的 shuffle, length, 和 print_statistics 功能。
#     具体的数据读取逻辑 (如 H5 读取) 由子类 (H5DeepfakeDataset) 实现。
#     """
#     def __init__(
#         self,
#         files: List[str],
#         labels: List[int],
#         preprocess: Optional[Callable] = None,
#         augmentations: Optional[Callable] = None,
#         shuffle: bool = False,  # 初始化时是否打乱
#         dataset2files: Optional[Dict[str, List[str]]] = None,
#     ):
#         self.files = files
#         self.labels = labels
#         self.preprocess = preprocess
#         self.augmentations = augmentations
#         self.dataset2files = dataset2files

#         if shuffle:
#             self.shuffle()

#     def shuffle(self):
#         """使用固定种子打乱数据，保证实验可复现性"""
#         # create fixed seed for reproducibility
#         idx = np.random.RandomState(42).permutation(len(self.files))
#         self.files = [self.files[i] for i in idx]
#         self.labels = [self.labels[i] for i in idx]

#     def __len__(self):
#         return len(self.files)

#     def __getitem__(self, idx):
#         """
#         默认的 getitem 实现。
#         注意：H5DeepfakeDataset 会完全覆盖此方法，因为它是从 H5 文件读取而非磁盘路径。
#         """
#         path = self.files[idx]
#         # 确保读取为 RGB，防止部分灰度图导致通道数错误
#         image = Image.open(path).convert('RGB') 
        
#         # 1. 图像增强 (PIL -> PIL)
#         if self.augmentations is not None:
#             image = self.augmentations(image)
            
#         # 2. 预处理 (PIL -> Tensor, 通常由 CLIP Processor 处理)
#         if self.preprocess is not None:
#             if isinstance(image, Image.Image):
#                 image = self.preprocess(image)
            
#         return {
#             "image": image,
#             "label": self.labels[idx],
#             "path": path,
#         }

#     def print_statistics(self):
#         """打印数据集的基础类别分布统计"""
#         print(f"Number of samples: {len(self.files)}")
#         unique, counts = np.unique(self.labels, return_counts=True)
#         print("Class distribution")
#         names = self.get_class_names()
#         for u, c in zip(unique, counts):
#             print(f"Class {u} ({names.get(u, 'Unknown')}): {c}")

#     def get_class_names(self) -> Dict[int, str]:
#         return {0: "Real", 1: "Fake"} # 默认二分类

# # ==============================================================================
# #  自定义增强类 
# # ==============================================================================

# class RandomJPEGCompression:
#     """
#     随机对 PIL 图像应用 JPEG 压缩伪影。
#     这对于 Deepfake 泛化性至关重要，能防止模型过拟合特定的无损/高质量压缩格式。
#     """
#     def __init__(self, quality_range=(50, 100), p=0.5):
#         self.quality_range = quality_range
#         self.p = p

#     def __call__(self, img: Image.Image) -> Image.Image:
#         if random.random() < self.p:
#             # 随机选择压缩质量
#             quality = random.randint(*self.quality_range)
            
#             # 在内存中进行编码和解码
#             buffer = io.BytesIO()
#             img.save(buffer, format='JPEG', quality=quality)
#             buffer.seek(0)
#             img = Image.open(buffer)
            
#         return img

# class RandomDownscaleUpscale:
#     """
#     [跨库杀手锏] 模拟不同分辨率的画质与上采样伪影。
#     FF++ 的人脸都很高清，但 Celeb-DF 很多是低分辨率伪造后再拉伸的。
#     这个增强能强迫模型不再依赖“高清高频特征”来判断真假，而是学习伪造的结构本质。
#     """
#     def __init__(self, size_range=(56, 112), p=0.3):
#         self.min_size, self.max_size = size_range
#         self.p = p

#     def __call__(self, img: Image.Image) -> Image.Image:
#         if random.random() < self.p:
#             # 1. 随机选一个极低的分辨率 (比如 64x64)
#             target_size = random.randint(self.min_size, self.max_size)
#             original_size = img.size
            
#             # 2. 缩小 (模拟低清视频，丢失高频细节)
#             img = img.resize((target_size, target_size), Image.BILINEAR)
            
#             # 3. 放大回原尺寸 (带入上采样模糊和锯齿)
#             img = img.resize(original_size, Image.BILINEAR)
#         return img

# # ==============================================================================
# #  增强策略初始化 (跨库极限版)
# # ==============================================================================

# def init_augmentations(image_size: int, mode: str): 
#     """
#     [R-ODC 跨库冲刺增强策略 - 去高频无遮挡版]
    
#     特点：
#     1. 包含 Resize 和 Normalize (一站式处理)。
#     2. ❌ 移除了 RandomErasing (防止字典学到黑色马赛克色块)。
#     3. ✅ 极限拉高了 JPEG/Blur/Downscale 的概率，彻底摧毁 FF++ 的高清捷径。
#     """
    
#     # CLIP 官方参数
#     clip_mean = [0.48145466, 0.4578275, 0.40821073]
#     clip_std  = [0.26862954, 0.26130258, 0.27577711]
    
#     # 基础组件：几何变换
#     geometric = [
#         T.Resize((image_size, image_size)), # 确保尺寸统一
#         T.RandomHorizontalFlip(p=0.5),
#         # 轻微的仿射变换，打破人脸绝对居中的假设，增加位置鲁棒性
#         T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR)
#     ]
    
#     # 基础组件：张量化与归一化
#     norm = [
#         T.ToTensor(),
#         T.Normalize(mean=clip_mean, std=clip_std)
#     ]

#     # 训练阶段：极限画质退化
#     if 'train' in mode: 
#         return T.Compose(
#             geometric + 
#             [
#                 # 1. 光照干扰：DFDC 数据集有很多死亡打光，稍微增加一点概率
#                 T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                
#                 # 2. [启用] 分辨率退化：专杀 Celeb-DF 等重度压缩拉伸数据集 (30% 概率)
#                 RandomDownscaleUpscale(size_range=(56, 112), p=0.3),
            
#                 # 3. [强化] 高斯模糊：概率高达 0.5！
#                 # 彻底破坏 FF++ 的特定相机噪点，逼迫模型学低频结构
#                 T.RandomApply([
#                     T.GaussianBlur(kernel_size=(3, 5), sigma=(0.5, 2.0)),
#                 ], p=0.5), 

#                 # 4. [强化] JPEG 压缩：概率提升到 0.5，质量下限压到 30！
#                 # 模拟微信/推特等社交媒体的极度视频压缩特征
#                 RandomJPEGCompression(quality_range=(30, 90), p=0.5)
#             ] + 
#             norm 
#         )
    
#     # 验证/测试阶段：纯净预处理，不加任何干扰
#     else: 
#         return T.Compose([
#             T.Resize((image_size, image_size)),
#             T.ToTensor(),
#             T.Normalize(mean=clip_mean, std=clip_std)
#         ])

# class BaseDataModule(pl.LightningDataModule):
#     """
#     Lightning DataModule 基类。
#     提供了标准的 train/val/test dataloader 接口。
#     H5DeepfakeDataModule 会继承此类并覆盖 train_dataloader 以实现 WeightedRandomSampler。
#     """
#     def __init__(self, config: Config, preprocess: Optional[Callable] = None):
#         super().__init__()
#         self.config = config
#         self.preprocess = preprocess
        
#         # 占位符，由 setup() 方法填充
#         self.train_dataset = None
#         self.val_dataset = None
#         self.test_dataset = None

#     def train_dataloader(self):
#         # 默认实现 (会被子类覆盖)
#         return DataLoader(
#             self.train_dataset,
#             batch_size=self.config.mini_batch_size,
#             num_workers=self.config.num_workers,
#             pin_memory=True,
#             shuffle=True, # 默认 shuffle
#         )

#     def val_dataloader(self):
#         return DataLoader(
#             self.val_dataset,
#             batch_size=self.config.mini_batch_size,
#             num_workers=self.config.num_workers,
#             pin_memory=True,
#             shuffle=False,
#         )

#     def test_dataloader(self):
#         return DataLoader(
#             self.test_dataset,
#             batch_size=self.config.mini_batch_size,
#             num_workers=self.config.num_workers,
#             pin_memory=True,
#             shuffle=False,
#         )



# src/dataset/base.py

from typing import Callable, Literal, Optional, Dict, List, Union
import io
import random
import lightning as pl
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

# 适配 torchvision 版本差异
try:
    from torchvision.transforms import v2 as T
except ImportError:
    from torchvision import transforms as T

from src.config import Config
from src.utils import logger
# 使用自定义 print，保持日志风格统一
from src.utils.logger import print 

class BaseDataset(Dataset):
    """
    通用 Dataset 基类。
    提供了基础的 shuffle, length, 和 print_statistics 功能。
    具体的数据读取逻辑 (如 H5 读取) 由子类 (H5DeepfakeDataset) 实现。
    """
    def __init__(
        self,
        files: List[str],
        labels: List[int],
        preprocess: Optional[Callable] = None,
        augmentations: Optional[Callable] = None,
        shuffle: bool = False,  # 初始化时是否打乱
        dataset2files: Optional[Dict[str, List[str]]] = None,
    ):
        self.files = files
        self.labels = labels
        self.preprocess = preprocess
        self.augmentations = augmentations
        self.dataset2files = dataset2files

        if shuffle:
            self.shuffle()

    def shuffle(self):
        """使用固定种子打乱数据，保证实验可复现性"""
        # create fixed seed for reproducibility
        idx = np.random.RandomState(42).permutation(len(self.files))
        self.files = [self.files[i] for i in idx]
        self.labels = [self.labels[i] for i in idx]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        默认的 getitem 实现。
        注意：H5DeepfakeDataset 会完全覆盖此方法，因为它是从 H5 文件读取而非磁盘路径。
        """
        path = self.files[idx]
        # 确保读取为 RGB，防止部分灰度图导致通道数错误
        image = Image.open(path).convert('RGB') 
        
        # 1. 图像增强 (PIL -> PIL)
        if self.augmentations is not None:
            image = self.augmentations(image)
            
        # 2. 预处理 (PIL -> Tensor, 通常由 CLIP Processor 处理)
        if self.preprocess is not None:
            if isinstance(image, Image.Image):
                image = self.preprocess(image)
            
        return {
            "image": image,
            "label": self.labels[idx],
            "path": path,
        }

    def print_statistics(self):
        """打印数据集的基础类别分布统计"""
        print(f"Number of samples: {len(self.files)}")
        unique, counts = np.unique(self.labels, return_counts=True)
        print("Class distribution")
        names = self.get_class_names()
        for u, c in zip(unique, counts):
            print(f"Class {u} ({names.get(u, 'Unknown')}): {c}")

    def get_class_names(self) -> Dict[int, str]:
        return {0: "Real", 1: "Fake"} # 默认二分类

# ==============================================================================
#  自定义增强类 (解决 Torchvision 旧版本不支持 PIL JPEG 压缩的问题)
# ==============================================================================

class RandomJPEGCompression:
    """
    随机对 PIL 图像应用 JPEG 压缩伪影。
    这对于 Deepfake 泛化性至关重要，能防止模型过拟合特定的压缩格式。
    """
    def __init__(self, quality_range=(50, 100), p=0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            # 随机选择压缩质量
            quality = random.randint(*self.quality_range)
            
            # 在内存中进行编码和解码
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=quality)
            buffer.seek(0)
            img = Image.open(buffer)
            
        return img

# ==============================================================================
#  增强策略初始化 (核心修改部分)
# ==============================================================================

# def init_augmentations(image_size: int, train: bool): 
#     """
#     [R-ODC 泛化性增强策略]
    
#     修改说明：
#     为了解决 Cross-Dataset (FF++ -> CDFv2) 的泛化问题，我们放宽了对高频信息的保护。
#     现在的目标是：模拟"未知域"的画质退化，迫使字典学习更本质的结构性伪影，
#     而不是死记 FF++ 的压缩噪声。
#     """
    
#     if train:
#         return T.Compose([
#             # 1. 基础翻转 (无损)
#             T.RandomHorizontalFlip(p=0.5),
            
#             # 2. 几何变换 (适度增强)
#             # 增加平移和缩放范围，模拟不同的人脸检测框偏差
#             T.RandomAffine(
#                 degrees=15, 
#                 translate=(0.1, 0.1), 
#                 scale=(0.9, 1.1),
#                 interpolation=T.InterpolationMode.BILINEAR
#             ),
            
#             # 3. 颜色抖动 (模拟光照)
#             # 亮度/对比度/饱和度 变化，防止过拟合特定色调
#             T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            
#             # 4. [关键新增] 高斯模糊
#             # 随机模糊，抹除细微的高频噪点，强迫 LoRA 关注更大范围的伪影
#             T.RandomApply([
#                 T.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0))
#             ], p=0.2), # 20% 的概率模糊

#             # 5. [关键新增] JPEG 压缩
#             # 模拟不同的压缩率，这是对抗 FF++ 过拟合的最强武器
#             RandomJPEGCompression(quality_range=(40, 90), p=0.3),
#         ])
#     else:
#         # 验证/测试阶段：不做任何增强，保持原始像素分布
#         return T.Compose([
#             T.Identity()
#         ])


class RandomDownscaleUpscale:
    """
    模拟不同分辨率的画质。
    先缩小 (丢失高频信息)，再放大回原尺寸 (产生模糊/锯齿)。
    这能强迫模型不再依赖“清晰度”来判断真假，这对 CDFv2 非常关键。
    """
    def __init__(self, size_range=(64, 224), p=0.5):
        self.min_size, self.max_size = size_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            # 1. 随机选一个低分辨率尺寸 (比如 64x64)
            target_size = random.randint(self.min_size, self.max_size)
            original_size = img.size
            
            # 2. 缩小 (使用 Bilinear，模拟常见的下采样)
            img = img.resize((target_size, target_size), Image.BILINEAR)
            
            # 3. 放大回原尺寸 (不仅恢复尺寸，还带入了上采样伪影)
            img = img.resize(original_size, Image.BILINEAR)
        return img

def init_augmentations(image_size: int, mode: str): 
    """
    [R-ODC 全阶段强增强策略 - 无遮挡版]
    
    特点：
    1. 全程启用强增强 (Train 模式)。
    2. 包含 Resize 和 Normalize (一站式处理)。
    3. ❌ 移除了 RandomErasing (防止字典学到黑块)。
    4. ✅ 保留了 JPEG/Blur/Jitter (防止字典死记硬背高清纹理)。
    """
    
    # CLIP 官方参数
    clip_mean = [0.48145466, 0.4578275, 0.40821073]
    clip_std  = [0.26862954, 0.26130258, 0.27577711]
    
    # 基础组件
    geometric = [
        T.Resize((image_size, image_size)), # 确保尺寸统一
        T.RandomHorizontalFlip(p=0.5),
        # 轻微的仿射变换，增加位置鲁棒性
        T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR)
    ]
    
    norm = [
        T.ToTensor(),
        T.Normalize(mean=clip_mean, std=clip_std)
    ]

    # 训练阶段：上强度，但不要遮挡
    if 'train' in mode: 
        return T.Compose(
            geometric + 
            [

                # RandomDownscaleUpscale(size_range=(56, 112), p=0.3),
                # 1. 颜色/光照干扰 (模拟不同摄像头)
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            
#             # 4. [关键新增] 高斯模糊
#             # 随机模糊，抹除细微的高频噪点，强迫 LoRA 关注更大范围的伪影
                T.RandomApply([
                    T.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0)),
                ], p=0.2), # 20% 的概率模糊


                RandomJPEGCompression(quality_range=(40, 90), p=0.3)
            ] + 
            norm 
            # ❌ 已移除 T.RandomErasing
        )
    
    # 验证/测试阶段：纯净预处理
    else: 
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=clip_mean, std=clip_std)
        ])


# def init_augmentations(image_size: int, mode: str): 
#     """
#     [R-ODC 全阶段强增强策略 - 无遮挡版]
    
#     特点：
#     1. 全程启用强增强 (Train 模式)。
#     2. 包含 Resize 和 Normalize (一站式处理)。
#     3. ❌ 移除了 RandomErasing (防止字典学到黑块)。
#     4. ✅ 保留了 JPEG/Blur/Jitter (防止字典死记硬背高清纹理)。
#     """
    
#     # CLIP 官方参数
#     clip_mean = [0.48145466, 0.4578275, 0.40821073]
#     clip_std  = [0.26862954, 0.26130258, 0.27577711]
    
#     # 基础组件
#     geometric = [
#         T.Resize((image_size, image_size)), # 确保尺寸统一
#         T.RandomHorizontalFlip(p=0.5),
#         # 轻微的仿射变换，增加位置鲁棒性
#         T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR)
#     ]
    
#     norm = [
#         T.ToTensor(),
#         T.Normalize(mean=clip_mean, std=clip_std)
#     ]

#     # 训练阶段：上强度，但不要遮挡
#     if 'train' in mode: 
#         return T.Compose(
#             geometric + 
#             [
#                 # 1. 光照 (保持不变)
#                 T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                
#                 # 2. [原有] 模糊与压缩 (降低一点概率，防止模型只学这个)
#                 T.RandomApply([T.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0))], p=0.1), # 0.2 -> 0.1
#                 RandomJPEGCompression(quality_range=(40, 90), p=0.2), # 0.3 -> 0.2

#                 # 3. [🔥新增] 针对 CDFv2 的泛化性增强
#                 # 模拟色阶丢失 (Quantization Artifacts)
#                 T.RandomPosterize(bits=4, p=0.2),
                
#                 # 模拟锐化/磨皮 (高频异常)
#                 T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
                
#                 # 模拟过度曝光/过暗 (CDFv2 很多室内暗光场景)
#                 T.RandomAutocontrast(p=0.2),
#             ] + 
#             norm 
#             # ❌ 已移除 T.RandomErasing
#         )
    
#     # 验证/测试阶段：纯净预处理
#     else: 
#         return T.Compose([
#             T.Resize((image_size, image_size)),
#             T.ToTensor(),
#             T.Normalize(mean=clip_mean, std=clip_std)
#         ])
        
        
# def init_augmentations(image_size: int, mode: str): 
#     """
#     mode: 'phase1_train', 'phase2_train', 'val'
#     """
    
#     # CLIP 官方参数
#     clip_mean = [0.48145466, 0.4578275, 0.40821073]
#     clip_std  = [0.26862954, 0.26130258, 0.27577711]
    
#     # --- 基础几何变换 (所有阶段通用) ---
#     # 这些变换不改变像素值（只改变位置），对重构任务是安全的
#     geometric_aug = [
#         T.Resize((image_size, image_size)),
#         T.RandomHorizontalFlip(p=0.5),
#         # 允许轻微的仿射变换，模拟人脸对齐误差
#         T.RandomAffine(
#                 degrees=15, 
#                 translate=(0.1, 0.1), 
#                 scale=(0.9, 1.1),
#                 interpolation=T.InterpolationMode.BILINEAR
#             )
#         # T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)) 
#     ]
    
#     # --- 归一化与Tensor转换 ---
#     normalize_and_tensor = [
#         T.ToTensor(),
#         T.Normalize(mean=clip_mean, std=clip_std)
#     ]

#     if mode == 'phase1_train':
#         # [核心修正] Phase 1: 结构学习 (Structure Learning)
#         # 目标：让字典学会本质特征，同时具备一定的抗干扰能力（不再是温室花朵）
#         # 策略：引入温和的画质退化 (JPEG, Blur)，但坚决不用破坏性增强 (Erasing, Strong Jitter)
#         return T.Compose(
#             geometric_aug + 
#             [
#                 # 1. 温和的 JPEG 压缩 (模拟真实数据)
#                 # 质量 70-100，概率 0.3。这能防止字典过拟合无损 PNG 纹理
#                 RandomJPEGCompression(quality_range=(40, 90), p=0.3),

#                 # 2. 极轻微的高斯模糊
#                 # sigma=(0.1, 1.0)，概率 0.2。防止字典死记硬背高频噪点
#                 T.RandomApply([
#                     T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))
#                 ], p=0.2),
#             ] + 
#             normalize_and_tensor
#         )

#     elif mode == 'phase2_train':
#         # [核心修正] Phase 2: 边界学习 (Boundary Learning)
#         # 目标：训练分类器 (Focal Loss) 的鲁棒性
#         # 策略：上强度！模拟恶劣环境
#         return T.Compose(
#             geometric_aug + 
#             [
#                 # 1. 强力 ColorJitter
#                 # 模拟不同光照条件和摄像头ISP差异
#                 T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),

#                 # 2. 强力 GaussianBlur
#                 # 模拟对焦失误或低分辨率上采样
#                 T.RandomApply([
#                     T.GaussianBlur(kernel_size=(3, 7), sigma=(0.1, 2.0))
#                 ], p=0.3), 

#                 # 3. 强力 JPEG压缩
#                 # 模拟社交媒体传输信道失真 (质量下限调低到 50)
#                 RandomJPEGCompression(quality_range=(50, 100), p=0.4), 
#             ] + 
#             normalize_and_tensor + 
#             [
#                 # 4. Random Erasing (放在 ToTensor 之后)
#                 # 仅在 Phase 2 开启，强迫分类器看局部特征
#                 # 注意：这可能会稍微干扰字典重构，但在 Phase 2 我们更看重分类边界
#                 T.RandomErasing(p=0.3, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0),
#             ]
#         )
    
#     else: # val / test
#         return T.Compose([
#             T.Resize((image_size, image_size)),
#             T.ToTensor(),
#             T.Normalize(mean=clip_mean, std=clip_std)
#         ])


class BaseDataModule(pl.LightningDataModule):
    """
    Lightning DataModule 基类。
    提供了标准的 train/val/test dataloader 接口。
    H5DeepfakeDataModule 会继承此类并覆盖 train_dataloader 以实现 WeightedRandomSampler。
    """
    def __init__(self, config: Config, preprocess: Optional[Callable] = None):
        super().__init__()
        self.config = config
        self.preprocess = preprocess
        
        # 占位符，由 setup() 方法填充
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def train_dataloader(self):
        # 默认实现 (会被子类覆盖)
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.mini_batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            shuffle=True, # 默认 shuffle
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.mini_batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.mini_batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            shuffle=False,
        )