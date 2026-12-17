"""Classification postprocessors: softmax, sigmoid (multi-label), identity (already probabilities)."""
from __future__ import annotations

from typing import Any

import numpy as np

from vision_runtime.exceptions import UnsupportedModelError
from vision_runtime.manifest import Manifest
from vision_runtime.postprocessing import register_postprocessor, sigmoid, softmax
from vision_runtime.preprocessing import Geometry
from vision_runtime.results import ClassificationResult, ClassPrediction


def _vector(outputs: dict[str, np.ndarray]) -> np.ndarray:
    value = outputs.get("logits")
    if value is None:
        value = outputs.get("probabilities")
    if value is None:
        raise UnsupportedModelError("Classification model must declare a 'logits' or 'probabilities' output")
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _class_name(manifest: Manifest, idx: int) -> str:
    return manifest.classes[idx] if idx < len(manifest.classes) else str(idx)


def _build(scores: np.ndarray, manifest: Manifest, geometry: Geometry, options: dict[str, Any],
           multi_label: bool) -> ClassificationResult:
    top_k = options.get("top_k", manifest.postprocessing.top_k)
    order = np.argsort(-scores, kind="stable")
    if multi_label:
        threshold = options.get("threshold", manifest.postprocessing.threshold)
        threshold = 0.5 if threshold is None else float(threshold)
        order = [i for i in order if scores[i] >= threshold]
        if top_k:
            order = order[: int(top_k)]
    else:
        order = list(order[: int(top_k) if top_k else len(order)])
    preds = [ClassPrediction(class_id=int(i), class_name=_class_name(manifest, int(i)), confidence=float(scores[i]))
             for i in order]
    return ClassificationResult(predictions=preds, scores=scores, multi_label=multi_label,
                                image_size=geometry.original_size)


@register_postprocessor("softmax")
def softmax_postprocessor(outputs, manifest, geometry, options) -> ClassificationResult:
    return _build(softmax(_vector(outputs)), manifest, geometry, options, multi_label=False)


@register_postprocessor("sigmoid")
def sigmoid_postprocessor(outputs, manifest, geometry, options) -> ClassificationResult:
    return _build(sigmoid(_vector(outputs)), manifest, geometry, options, multi_label=True)


@register_postprocessor("identity")
def identity_postprocessor(outputs, manifest, geometry, options) -> ClassificationResult:
    multi = bool(manifest.postprocessing.params.get("multi_label", False))
    return _build(_vector(outputs), manifest, geometry, options, multi_label=multi)
