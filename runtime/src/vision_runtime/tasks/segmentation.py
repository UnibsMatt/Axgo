"""Semantic segmentation postprocessors."""
from __future__ import annotations

import numpy as np

from vision_runtime.exceptions import UnsupportedModelError
from vision_runtime.postprocessing import register_postprocessor, sigmoid, softmax
from vision_runtime.preprocessing import resize_to_original
from vision_runtime.results import SegmentationResult


def _classes(manifest, n: int) -> list[str]:
    names = list(manifest.classes)
    if len(names) < n:
        names += [str(i) for i in range(len(names), n)]
    return names[:n] if n else names


def _from_mask(outputs, manifest, geometry) -> SegmentationResult:
    mask = np.asarray(outputs["segmentation_mask"])
    while mask.ndim > 2 and mask.shape[0] == 1:
        mask = mask[0]
    mask = resize_to_original(mask.astype(np.int32), geometry, nearest=True).astype(np.int32)
    n = max(len(manifest.classes), int(mask.max()) + 1 if mask.size else 0)
    present = sorted(int(v) for v in np.unique(mask))
    scores = [float((mask == i).mean()) for i in range(n)]
    return SegmentationResult(mask=mask, classes=_classes(manifest, n), scores=scores, present_classes=present,
                              image_size=geometry.original_size)


def _logits(outputs) -> np.ndarray:
    logits = outputs.get("segmentation_logits")
    if logits is None:
        raise UnsupportedModelError("Segmentation model must output 'segmentation_logits' or 'segmentation_mask'")
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim == 2:
        logits = logits[None]
    if logits.ndim != 3:
        raise UnsupportedModelError(f"Segmentation logits must be CxHxW per sample, got {logits.shape}")
    return logits


@register_postprocessor("segmentation_argmax")
def argmax_postprocessor(outputs, manifest, geometry, options) -> SegmentationResult:
    if "segmentation_logits" not in outputs and "segmentation_mask" in outputs:
        return _from_mask(outputs, manifest, geometry)
    logits = _logits(outputs)
    if logits.shape[0] == 1:
        return sigmoid_postprocessor(outputs, manifest, geometry, options)
    probs = softmax(logits, axis=0)
    # Upsample per-class probabilities, then argmax at original resolution (smoother than resizing labels).
    probs_full = np.stack([resize_to_original(p, geometry) for p in probs])
    mask = probs_full.argmax(axis=0).astype(np.int32)
    n = probs.shape[0]
    return SegmentationResult(mask=mask, classes=_classes(manifest, n),
                              scores=[float(p.mean()) for p in probs_full],
                              present_classes=sorted(int(v) for v in np.unique(mask)),
                              image_size=geometry.original_size)


@register_postprocessor("segmentation_sigmoid")
def sigmoid_postprocessor(outputs, manifest, geometry, options) -> SegmentationResult:
    if "segmentation_logits" not in outputs and "segmentation_mask" in outputs:
        return _from_mask(outputs, manifest, geometry)
    logits = _logits(outputs)
    threshold = options.get("threshold", manifest.postprocessing.threshold)
    threshold = 0.5 if threshold is None else float(threshold)
    prob = resize_to_original(sigmoid(logits[0]), geometry)
    mask = (prob >= threshold).astype(np.int32)
    classes = list(manifest.classes) or ["background", "foreground"]
    if len(classes) == 1:
        classes = ["background", classes[0]]
    return SegmentationResult(mask=mask, classes=classes, scores=[float(1 - prob.mean()), float(prob.mean())],
                              present_classes=sorted(int(v) for v in np.unique(mask)),
                              image_size=geometry.original_size)
