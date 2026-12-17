"""Standardized prediction results. Arrays stay NumPy arrays; ``to_dict`` gives a JSON-friendly view."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _array_summary(arr: np.ndarray | None) -> dict[str, Any] | None:
    if arr is None:
        return None
    return {"shape": list(arr.shape), "dtype": str(arr.dtype)}


@dataclass
class PredictionResult:
    task: str
    image_size: tuple[int, int] | None = None  # (height, width) of the original input image

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        return {"task": self.task, "image_size": list(self.image_size) if self.image_size else None}


@dataclass
class ClassPrediction:
    class_id: int
    class_name: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {"class_id": self.class_id, "class_name": self.class_name, "confidence": self.confidence}


@dataclass
class ClassificationResult(PredictionResult):
    task: str = "classification"
    predictions: list[ClassPrediction] = field(default_factory=list)
    scores: np.ndarray | None = None  # full probability vector
    multi_label: bool = False

    @property
    def top(self) -> ClassPrediction | None:
        return self.predictions[0] if self.predictions else None

    @property
    def label(self) -> str | None:
        return self.top.class_name if self.top else None

    @property
    def class_id(self) -> int | None:
        return self.top.class_id if self.top else None

    @property
    def confidence(self) -> float | None:
        return self.top.confidence if self.top else None

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        data = super().to_dict(include_arrays)
        data["multi_label"] = self.multi_label
        data["predictions"] = [p.to_dict() for p in self.predictions]
        if include_arrays and self.scores is not None:
            data["scores"] = self.scores.tolist()
        return data

    def __repr__(self) -> str:
        preds = ", ".join(f"{p.class_name}={p.confidence:.3f}" for p in self.predictions[:5])
        return f"ClassificationResult({preds})"


@dataclass
class AnomalyResult(PredictionResult):
    task: str = "anomaly"
    anomaly_score: float = 0.0  # normalized to [0, 1] when the manifest provides normalization
    is_anomalous: bool = False
    threshold: float = 0.5
    raw_score: float | None = None
    anomaly_map: np.ndarray | None = None  # float32 HxW in [0, 1], original image size
    predicted_mask: np.ndarray | None = None  # bool HxW, original image size

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        data = super().to_dict(include_arrays)
        data.update({
            "anomaly_score": self.anomaly_score,
            "is_anomalous": self.is_anomalous,
            "threshold": self.threshold,
            "raw_score": self.raw_score,
        })
        if include_arrays:
            data["anomaly_map"] = self.anomaly_map.tolist() if self.anomaly_map is not None else None
            data["predicted_mask"] = self.predicted_mask.tolist() if self.predicted_mask is not None else None
        else:
            data["anomaly_map"] = _array_summary(self.anomaly_map)
            data["predicted_mask"] = _array_summary(self.predicted_mask)
        return data

    def __repr__(self) -> str:
        return (f"AnomalyResult(anomaly_score={self.anomaly_score:.4f}, is_anomalous={self.is_anomalous}, "
                f"map={None if self.anomaly_map is None else self.anomaly_map.shape})")


@dataclass
class SegmentationResult(PredictionResult):
    task: str = "segmentation"
    mask: np.ndarray | None = None  # int32 HxW, original image size, pixel = class index
    classes: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)  # per-class mean probability over the image
    present_classes: list[int] = field(default_factory=list)

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        data = super().to_dict(include_arrays)
        data["classes"] = list(self.classes)
        data["scores"] = list(self.scores)
        data["present_classes"] = list(self.present_classes)
        data["mask"] = (self.mask.tolist() if self.mask is not None else None) if include_arrays else _array_summary(self.mask)
        return data

    def __repr__(self) -> str:
        names = [self.classes[i] if i < len(self.classes) else str(i) for i in self.present_classes]
        return f"SegmentationResult(mask={None if self.mask is None else self.mask.shape}, present={names})"
