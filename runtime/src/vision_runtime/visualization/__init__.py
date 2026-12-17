"""Optional visualization helpers (NumPy + Pillow only; no heavy dependencies).

All functions accept the same image inputs as ``VisionModel.predict`` and return a PIL RGB image.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision_runtime.preprocessing import ImageInput, to_pil
from vision_runtime.results import AnomalyResult, ClassificationResult, SegmentationResult

_DEFAULT_PALETTE = [
    (0, 0, 0), (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
    (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128),
]


def jet_colormap(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] (HxW) to a jet-like RGB uint8 image (HxWx3)."""
    v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def anomaly_heatmap(anomaly_map: np.ndarray) -> Image.Image:
    """Colorize an anomaly map (HxW, values in [0, 1])."""
    return Image.fromarray(jet_colormap(anomaly_map), mode="RGB")


def _base(image: ImageInput, size: tuple[int, int] | None, color_order: str = "RGB") -> Image.Image:
    img = to_pil(image, color_order)
    if size is not None and (img.height, img.width) != tuple(size):
        img = img.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return img


def overlay_anomaly(image: ImageInput, result: AnomalyResult, alpha: float = 0.5, draw_mask_contour: bool = True,
                    color_order: str = "RGB") -> Image.Image:
    """Blend the anomaly heatmap over the image and outline the predicted mask."""
    if result.anomaly_map is None:
        return draw_label(_base(image, None, color_order), f"score {result.anomaly_score:.3f}",
                          (220, 38, 38) if result.is_anomalous else (22, 163, 74))
    base = _base(image, result.anomaly_map.shape, color_order)
    blended = Image.blend(base, anomaly_heatmap(result.anomaly_map), alpha)
    if draw_mask_contour and result.predicted_mask is not None and result.predicted_mask.any():
        blended = overlay_mask(blended, result.predicted_mask, color=(255, 0, 0), alpha=0.0, contour=True)
    label = f"{'ANOMALOUS' if result.is_anomalous else 'normal'} {result.anomaly_score:.3f}"
    return draw_label(blended, label, (220, 38, 38) if result.is_anomalous else (22, 163, 74))


def _contour(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    interior = m.copy()
    interior[1:, :] &= m[:-1, :]
    interior[:-1, :] &= m[1:, :]
    interior[:, 1:] &= m[:, :-1]
    interior[:, :-1] &= m[:, 1:]
    return m & ~interior


def overlay_mask(image: ImageInput, mask: np.ndarray, color: Sequence[int] = (255, 0, 0), alpha: float = 0.4,
                 contour: bool = True, color_order: str = "RGB") -> Image.Image:
    """Overlay a boolean mask (HxW) on the image."""
    mask = np.asarray(mask).astype(bool)
    base = np.asarray(_base(image, mask.shape, color_order), dtype=np.float32)
    col = np.asarray(color, dtype=np.float32)
    if alpha > 0:
        base[mask] = base[mask] * (1 - alpha) + col * alpha
    if contour:
        base[_contour(mask)] = col
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def overlay_segmentation(image: ImageInput, result: SegmentationResult | np.ndarray, alpha: float = 0.5,
                         palette: Sequence[Sequence[int]] | None = None, ignore_index: int | None = 0,
                         color_order: str = "RGB") -> Image.Image:
    """Overlay a class-index mask using a palette (class 0 = background is left transparent by default)."""
    mask = result.mask if isinstance(result, SegmentationResult) else np.asarray(result)
    palette = list(palette or _DEFAULT_PALETTE)
    base = np.asarray(_base(image, mask.shape, color_order), dtype=np.float32)
    colors = np.asarray([palette[i % len(palette)] for i in range(int(mask.max()) + 1)], dtype=np.float32)
    color_img = colors[mask.clip(0)]
    sel = np.ones(mask.shape, dtype=bool) if ignore_index is None else mask != ignore_index
    base[sel] = base[sel] * (1 - alpha) + color_img[sel] * alpha
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def draw_label(image: ImageInput | Image.Image, text: str, color: Sequence[int] = (37, 99, 235)) -> Image.Image:
    img = image.copy() if isinstance(image, Image.Image) else to_pil(image)
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    box = draw.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.rectangle((0, 0, w + 8, h + 8), fill=tuple(color))
    draw.text((4, 4 - box[1]), text, fill=(255, 255, 255), font=font)
    return img


def draw_classification_label(image: ImageInput, result: ClassificationResult, top_k: int = 1,
                              color_order: str = "RGB") -> Image.Image:
    preds = result.predictions[:max(top_k, 1)]
    text = "  ".join(f"{p.class_name} {p.confidence:.2f}" for p in preds) or "no prediction"
    return draw_label(_base(image, None, color_order), text)


__all__ = [
    "jet_colormap", "anomaly_heatmap", "overlay_anomaly", "overlay_mask", "overlay_segmentation",
    "draw_label", "draw_classification_label",
]
