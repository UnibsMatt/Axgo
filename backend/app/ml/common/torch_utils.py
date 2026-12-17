"""Shared PyTorch helpers. Import only from trainer/exporter code paths (never at plugin import time)."""
from __future__ import annotations

import gc
import logging
import random
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_device(requested: str | None) -> str:
    requested = (requested or "auto").lower()
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False in this worker")
        index = int(requested.split(":")[1]) if ":" in requested else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {index} not present (found {torch.cuda.device_count()})")
        return f"cuda:{index}"
    return "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def load_mask(path: Path, binary: bool = False) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.array(img.convert("L"))
    return (arr > 127).astype(np.int64) if binary else arr.astype(np.int64)


def build_image_transform(image_size: int | Sequence[int], train: bool, aug: Any = None,
                          mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD) -> Callable:
    from torchvision.transforms import v2 as T

    size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
    ops: list[Any] = [T.ToImage()]
    if train and aug is not None and getattr(aug, "random_resized_crop", False):
        ops.append(T.RandomResizedCrop(size, scale=(0.7, 1.0), antialias=True))
    else:
        ops.append(T.Resize(size, antialias=True))
    if train and aug is not None:
        if aug.horizontal_flip:
            ops.append(T.RandomHorizontalFlip())
        if aug.vertical_flip:
            ops.append(T.RandomVerticalFlip())
        if aug.rotation_degrees:
            ops.append(T.RandomRotation(aug.rotation_degrees))
        if aug.color_jitter:
            j = aug.color_jitter
            ops.append(T.ColorJitter(brightness=j, contrast=j, saturation=j))
    ops += [T.ToDtype(torch.float32, scale=True), T.Normalize(mean=list(mean), std=list(std))]
    return T.Compose(ops)


class ClassificationDataset(Dataset):
    def __init__(self, samples: list, class_names: list[str], transform: Callable, multi_label: bool = False) -> None:
        self.samples = samples
        self.index = {name: i for i, name in enumerate(class_names)}
        self.num_classes = len(class_names)
        self.transform = transform
        self.multi_label = multi_label

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        image = self.transform(load_rgb(s.image_path))
        if self.multi_label:
            target = torch.zeros(self.num_classes, dtype=torch.float32)
            for label in s.labels:
                target[self.index[label]] = 1.0
        else:
            target = torch.tensor(self.index[s.labels[0]], dtype=torch.long)
        return image, target


def build_optimizer(name: str, params, lr: float, weight_decay: float, momentum: float = 0.9):
    params = [p for p in params if p.requires_grad]
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(name: str, optimizer, epochs: int):
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 1), gamma=0.1)
    return None


def safe_num_workers(num_workers: int) -> int:
    """DataLoader worker count usable from the current process.

    Daemonic processes (e.g. Celery prefork children) may not start child processes, so multi-process
    data loading would crash with "daemonic processes are not allowed to have children". The Celery task
    clears the flag (app/workers/tasks.py); this is the safety net if a job runs in a daemon anyway.
    """
    import logging
    import multiprocessing

    if num_workers > 0 and multiprocessing.current_process().daemon:
        logging.getLogger(__name__).warning(
            "Running in a daemonic process: using num_workers=0 instead of %d", num_workers)
        return 0
    return num_workers


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, device: str):
    from torch.utils.data import DataLoader

    num_workers = safe_num_workers(num_workers)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


class EarlyStopper:
    def __init__(self, patience: int, mode: str, min_delta: float = 0.0) -> None:
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best: float | None = None
        self.bad_epochs = 0

    def improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta

    def step(self, value: float) -> tuple[bool, bool]:
        """Returns (is_best, should_stop)."""
        if self.improved(value):
            self.best = value
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience


def cuda_memory_stats(device: str) -> dict[str, float]:
    if not device.startswith("cuda"):
        return {}
    idx = torch.device(device).index or 0
    return {
        "gpu_mem_allocated_mb": torch.cuda.memory_allocated(idx) / 2**20,
        "gpu_mem_peak_mb": torch.cuda.max_memory_allocated(idx) / 2**20,
    }
