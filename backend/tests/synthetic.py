"""Small synthetic datasets so the ML tests run on CPU in seconds."""
from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.ml.datasets.snapshot import DatasetSnapshot, Sample


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def color_image(color: tuple[int, int, int], size: int = 48, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array(color, dtype=np.int16)[None, None, :]
    noise = rng.integers(-30, 30, size=(size, size, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def texture_image(seed: int, size: int = 64, defect: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Regular stripe texture; defect = bright square blob. Returns (image, binary mask)."""
    rng = random.Random(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    stripes = (np.sin(xx / 3.0) * 40 + 120).astype(np.int16)
    img = np.stack([stripes, stripes, stripes], -1) + np.random.default_rng(seed).integers(-8, 8, (size, size, 3))
    mask = np.zeros((size, size), np.uint8)
    if defect:
        s = rng.randint(10, 18)
        x0, y0 = rng.randint(4, size - s - 4), rng.randint(4, size - s - 4)
        img[y0:y0 + s, x0:x0 + s] = [250, 40, 40]
        mask[y0:y0 + s, x0:x0 + s] = 255
    return np.clip(img, 0, 255).astype(np.uint8), mask


def classification_snapshot(root: Path, per_class: int = 12) -> DatasetSnapshot:
    root.mkdir(parents=True, exist_ok=True)
    colors = {"red": (200, 40, 40), "blue": (40, 40, 200)}
    samples = []
    for name, color in colors.items():
        for i in range(per_class):
            p = root / f"{name}_{i}.png"
            Image.fromarray(color_image(color, seed=i)).save(p)
            split = "test" if i >= per_class - 2 else "unassigned"
            samples.append(Sample(id=f"{name}{i}", image_path=p, labels=[name], split=split))
    return DatasetSnapshot(task="classification", classes=[{"name": "red", "index": 0}, {"name": "blue", "index": 1}],
                           samples=samples, dataset_id="ds-cls", version=1)


def anomaly_snapshot(root: Path, normals: int = 16, anomalies: int = 4) -> DatasetSnapshot:
    root.mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(normals):
        img, _ = texture_image(i)
        p = root / f"good_{i}.png"
        Image.fromarray(img).save(p)
        samples.append(Sample(id=f"n{i}", image_path=p, anomaly_label="normal",
                              split="test" if i >= normals - 3 else "unassigned"))
    for i in range(anomalies):
        img, mask = texture_image(100 + i, defect=True)
        p, mp = root / f"bad_{i}.png", root / f"bad_{i}_mask.png"
        Image.fromarray(img).save(p)
        Image.fromarray(mask).save(mp)
        samples.append(Sample(id=f"a{i}", image_path=p, anomaly_label="anomalous", mask_path=mp,
                              defect_category="blob", split="test" if i % 2 else "unassigned"))
    return DatasetSnapshot(task="anomaly", classes=[], samples=samples, dataset_id="ds-ano", version=1)


def segmentation_snapshot(root: Path, n: int = 10) -> DatasetSnapshot:
    root.mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(n):
        img = np.full((48, 48, 3), 30, np.uint8)
        mask = np.zeros((48, 48), np.uint8)
        im = Image.fromarray(img)
        mk = Image.fromarray(mask)
        d, dm = ImageDraw.Draw(im), ImageDraw.Draw(mk)
        x = 5 + (i * 3) % 20
        d.ellipse([x, x, x + 18, x + 18], fill=(220, 220, 50))
        dm.ellipse([x, x, x + 18, x + 18], fill=1)
        p, mp = root / f"img_{i}.png", root / f"img_{i}_mask.png"
        im.save(p)
        mk.save(mp)
        samples.append(Sample(id=f"s{i}", image_path=p, mask_path=mp, split="test" if i >= n - 2 else "unassigned"))
    return DatasetSnapshot(task="segmentation", classes=[{"name": "background", "index": 0}, {"name": "blob", "index": 1}],
                           samples=samples, dataset_id="ds-seg", version=1)
