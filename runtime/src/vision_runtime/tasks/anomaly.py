"""Anomaly detection postprocessor (image score + pixel anomaly map + predicted mask)."""
from __future__ import annotations

import numpy as np

from vision_runtime.exceptions import UnsupportedModelError
from vision_runtime.postprocessing import anomaly_normalizers, register_postprocessor
from vision_runtime.preprocessing import resize_to_original
from vision_runtime.results import AnomalyResult


def _to_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise UnsupportedModelError(f"Anomaly map/mask must be HxW or 1xHxW per sample, got {arr.shape}")
    return arr


@register_postprocessor("anomaly")
def anomaly_postprocessor(outputs, manifest, geometry, options) -> AnomalyResult:
    post = manifest.postprocessing
    params = post.params
    score_norm, map_norm = anomaly_normalizers(params)
    threshold = options.get("threshold", post.threshold)
    threshold = 0.5 if threshold is None else float(threshold)
    pixel_threshold = options.get("pixel_threshold", params.get("pixel_threshold", threshold))
    pixel_threshold = threshold if pixel_threshold is None else float(pixel_threshold)

    raw_map = outputs.get("anomaly_map")
    raw_map = _to_2d(raw_map).astype(np.float32) if raw_map is not None else None

    raw_score_arr = outputs.get("anomaly_score")
    if raw_score_arr is not None:
        raw_score = float(np.asarray(raw_score_arr, dtype=np.float64).reshape(-1)[0])
    elif raw_map is not None and params.get("score_from_map", True):
        raw_score = float(raw_map.max())
    else:
        raise UnsupportedModelError("Anomaly model must output 'anomaly_score' or 'anomaly_map'")

    score = float(score_norm(np.float32(raw_score)))
    is_anomalous = bool(score >= threshold)
    label_out = outputs.get("anomaly_label")
    if label_out is not None and "threshold" not in options and not params.get("ignore_model_label", False):
        # A model-provided label is authoritative unless the user overrides the threshold.
        is_anomalous = bool(np.asarray(label_out).reshape(-1)[0])

    anomaly_map = predicted_mask = None
    if raw_map is not None:
        norm_map = map_norm(raw_map)
        anomaly_map = resize_to_original(norm_map, geometry).astype(np.float32)
    mask_out = outputs.get("anomaly_mask")
    if mask_out is not None and "pixel_threshold" not in options and "threshold" not in options:
        predicted_mask = resize_to_original(_to_2d(mask_out).astype(bool), geometry, nearest=True).astype(bool)
    elif anomaly_map is not None:
        predicted_mask = anomaly_map >= pixel_threshold

    return AnomalyResult(
        anomaly_score=score, is_anomalous=is_anomalous, threshold=threshold, raw_score=raw_score,
        anomaly_map=anomaly_map, predicted_mask=predicted_mask, image_size=geometry.original_size,
    )
