"""Image input normalization and manifest-driven preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image

from vision_runtime.exceptions import InputError
from vision_runtime.manifest import Manifest

ImageInput = Union[str, Path, Image.Image, np.ndarray]

_INTERP = {
    "bilinear": Image.Resampling.BILINEAR,
    "nearest": Image.Resampling.NEAREST,
    "bicubic": Image.Resampling.BICUBIC,
}


def to_pil(image: Any, color_order: str = "RGB") -> Image.Image:
    """Convert a path, PIL image or NumPy array (HxW, HxWx1/3/4; uint8 or float in [0,1]) to an RGB PIL image.

    ``color_order='BGR'`` declares that a NumPy array uses OpenCV channel order.
    """
    color_order = color_order.upper()
    if color_order not in ("RGB", "BGR"):
        raise InputError(f"color_order must be 'RGB' or 'BGR', got {color_order!r}")
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise InputError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                img.load()
                return _pil_to_rgb(img)
        except InputError:
            raise
        except Exception as exc:
            raise InputError(f"Cannot read image {path}: {exc}") from exc
    if isinstance(image, Image.Image):
        return _pil_to_rgb(image)
    if isinstance(image, np.ndarray):
        return _array_to_pil(image, color_order)
    raise InputError(f"Unsupported image type {type(image).__name__}; use a path, PIL.Image or numpy.ndarray")


def _pil_to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img.copy()
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        arr = arr / max(arr.max(), 1.0) * 255.0
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return img.convert("RGB")


def _array_to_pil(arr: np.ndarray, color_order: str) -> Image.Image:
    if arr.size == 0:
        raise InputError("Empty image array")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
        raise InputError(f"Expected an HxW, HxWx1, HxWx3 or HxWx4 array, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise InputError("Image array contains NaN or Inf")
        if arr.min() < 0 or arr.max() > 1.0 + 1e-6:
            if arr.max() <= 255.0 and arr.min() >= 0:
                arr = arr.astype(np.float32)
            else:
                raise InputError("Float image arrays must be in [0, 1] (or [0, 255])")
        else:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    elif arr.dtype == np.uint16:
        arr = (arr / 257).astype(np.uint8)
    elif arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype != np.uint8:
        if arr.min() < 0 or arr.max() > 255:
            raise InputError(f"Integer image arrays must be in [0, 255], got dtype {arr.dtype}")
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    if color_order == "BGR":
        arr = arr[:, :, [2, 1, 0, 3][: arr.shape[2]]]
    img = Image.fromarray(np.ascontiguousarray(arr))
    return _pil_to_rgb(img)


@dataclass(frozen=True)
class Geometry:
    """How the original image maps into the model input; used to map dense outputs back."""

    original_size: tuple[int, int]  # (H, W)
    input_size: tuple[int, int]  # (H, W)
    mode: str = "stretch"
    # letterbox: region of the input occupied by the image (top, left, height, width)
    content_box: tuple[int, int, int, int] | None = None
    # center_crop: region of the original covered by the input (top, left, height, width)
    crop_box: tuple[int, int, int, int] | None = None


def _resize_pil(img: Image.Image, manifest: Manifest) -> tuple[Image.Image, Geometry]:
    pre = manifest.preprocessing
    th, tw = pre.resize
    interp = _INTERP.get(pre.interpolation, Image.Resampling.BILINEAR)
    w, h = img.size
    if pre.resize_mode == "letterbox":
        scale = min(tw / w, th / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = img.resize((nw, nh), interp)
        canvas = Image.new("RGB", (tw, th), (0, 0, 0))
        top, left = (th - nh) // 2, (tw - nw) // 2
        canvas.paste(resized, (left, top))
        return canvas, Geometry((h, w), (th, tw), "letterbox", content_box=(top, left, nh, nw))
    if pre.resize_mode == "center_crop":
        scale = max(tw / w, th / h)
        nw, nh = max(tw, round(w * scale)), max(th, round(h * scale))
        resized = img.resize((nw, nh), interp)
        left, top = (nw - tw) // 2, (nh - th) // 2
        cropped = resized.crop((left, top, left + tw, top + th))
        crop_box = (round(top / scale), round(left / scale), round(th / scale), round(tw / scale))
        return cropped, Geometry((h, w), (th, tw), "center_crop", crop_box=crop_box)
    return img.resize((tw, th), interp), Geometry((h, w), (th, tw), "stretch")


def preprocess_image(image: ImageInput, manifest: Manifest, color_order: str = "RGB") -> tuple[np.ndarray, Geometry]:
    """Return a single preprocessed tensor (C,H,W or H,W,C, no batch dim) and its Geometry."""
    pil = to_pil(image, color_order)
    resized, geometry = _resize_pil(pil, manifest)
    spec, pre = manifest.input, manifest.preprocessing
    arr = np.asarray(resized, dtype=np.uint8)  # HxWx3 RGB
    if spec.color_space == "BGR":
        arr = arr[:, :, ::-1]
    elif spec.color_space == "GRAY":
        arr = np.asarray(resized.convert("L"), dtype=np.uint8)[:, :, None]
    if spec.dtype == "uint8":
        out = arr
    else:
        out = arr.astype(np.float32) * np.float32(pre.scale)
        if pre.normalization:
            mean = np.asarray(pre.normalization["mean"], dtype=np.float32)
            std = np.asarray(pre.normalization["std"], dtype=np.float32)
            out = (out - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
        out = out.astype(np.float16 if spec.dtype == "float16" else np.float32)
    if spec.layout == "NCHW":
        out = np.transpose(out, (2, 0, 1))
    return np.ascontiguousarray(out), geometry


def resize_to_original(arr: np.ndarray, geometry: Geometry, nearest: bool = False) -> np.ndarray:
    """Map a dense HxW model-resolution array back to the original image resolution."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D map, got shape {arr.shape}")
    oh, ow = geometry.original_size
    in_h, in_w = geometry.input_size
    # Model outputs may be at a different resolution than the input (e.g. strided maps): rescale first.
    if arr.shape != (in_h, in_w):
        arr = _resize_array(arr, (in_h, in_w), nearest)
    if geometry.mode == "letterbox" and geometry.content_box:
        top, left, h, w = geometry.content_box
        arr = arr[top:top + h, left:left + w]
        return _resize_array(arr, (oh, ow), nearest)
    if geometry.mode == "center_crop" and geometry.crop_box:
        top, left, h, w = geometry.crop_box
        full = np.zeros((oh, ow), dtype=arr.dtype)
        h, w = min(h, oh - top), min(w, ow - left)
        full[top:top + h, left:left + w] = _resize_array(arr, (h, w), nearest)
        return full
    return _resize_array(arr, (oh, ow), nearest)


def _resize_array(arr: np.ndarray, size: tuple[int, int], nearest: bool) -> np.ndarray:
    h, w = size
    if arr.shape == (h, w):
        return arr
    if nearest or arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.integer):
        dtype = arr.dtype
        img = Image.fromarray(arr.astype(np.int32), mode="I")
        return np.asarray(img.resize((w, h), Image.Resampling.NEAREST)).astype(dtype)
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)


__all__ = ["ImageInput", "Geometry", "to_pil", "preprocess_image", "resize_to_original"]
