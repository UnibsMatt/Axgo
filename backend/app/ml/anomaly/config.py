"""Anomaly detection configs. Shared base + per-model configs (rendered as dynamic forms)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


def _ui(group: str) -> dict:
    return {"ui_group": group}


class AnomalyBaseConfig(BaseModel):
    image_size: int = Field(256, ge=64, le=1024, title="Image size (px)", json_schema_extra=_ui("Data"))
    batch_size: int = Field(16, ge=1, le=256, json_schema_extra=_ui("Data"))
    num_workers: int = Field(2, ge=0, le=32, title="Data loader workers", json_schema_extra=_ui("Data"))
    normal_holdout: float = Field(
        0.2, ge=0.05, le=0.5, title="Normal hold-out ratio",
        description="Fraction of unassigned normal images held out for validation/threshold calibration",
        json_schema_extra=_ui("Data"))
    threshold_mode: Literal["adaptive", "manual"] = Field(
        "adaptive", description="adaptive = F1-optimal on validation (or high normal percentile when no "
                                "anomalous validation images); manual = use manual_threshold",
        json_schema_extra=_ui("Threshold"))
    manual_threshold: float = Field(0.5, gt=0, lt=1, title="Manual threshold (normalized score)",
                                    json_schema_extra=_ui("Threshold"))
    seed: int = Field(42, ge=0, json_schema_extra=_ui("Reproducibility"))


class FeatureGaussianConfig(AnomalyBaseConfig):
    backbone: Literal["resnet18", "wide_resnet50_2"] = Field("resnet18", json_schema_extra=_ui("Model"))
    pretrained: bool = Field(True, title="ImageNet-pretrained backbone", json_schema_extra=_ui("Model"))
    normalization: Literal["min_max", "none"] = Field(
        "min_max", description="Score normalization stored in the export manifest", json_schema_extra=_ui("Threshold"))
    smoothing_kernel: int = Field(5, ge=1, le=31, title="Anomaly map smoothing kernel (odd)",
                                  json_schema_extra=_ui("Model"))
    normal_percentile: float = Field(99.0, ge=50, le=100,
                                     title="Normal percentile for threshold (no anomalous val images)",
                                     json_schema_extra=_ui("Threshold"))


class AnomalibCommonConfig(AnomalyBaseConfig):
    center_crop: int | None = Field(None, ge=32, le=1024, title="Center crop size (preprocessing, optional)",
                                    json_schema_extra=_ui("Preprocessing"))
    accelerator_precision: Literal["32", "16-mixed", "bf16-mixed"] = Field(
        "32", title="Trainer precision (GPU only for mixed)", json_schema_extra=_ui("Model"))


class PatchcoreConfig(AnomalibCommonConfig):
    backbone: Literal["wide_resnet50_2", "resnet18", "resnet50"] = Field("wide_resnet50_2",
                                                                         json_schema_extra=_ui("Model"))
    layers: list[str] = Field(default_factory=lambda: ["layer2", "layer3"], json_schema_extra=_ui("Model"))
    pre_trained: bool = Field(True, json_schema_extra=_ui("Model"))
    coreset_sampling_ratio: float = Field(0.1, gt=0, le=1, json_schema_extra=_ui("Model"))
    num_neighbors: int = Field(9, ge=1, le=64, json_schema_extra=_ui("Model"))


class PadimConfig(AnomalibCommonConfig):
    backbone: Literal["resnet18", "wide_resnet50_2"] = Field("resnet18", json_schema_extra=_ui("Model"))
    layers: list[str] = Field(default_factory=lambda: ["layer1", "layer2", "layer3"], json_schema_extra=_ui("Model"))
    pre_trained: bool = Field(True, json_schema_extra=_ui("Model"))
    n_features: int | None = Field(None, ge=1, le=1000, title="Random feature subset (None = model default)",
                                   json_schema_extra=_ui("Model"))


class EfficientAdConfig(AnomalibCommonConfig):
    batch_size: int = Field(1, ge=1, le=1, description="EfficientAD requires train batch size 1",
                            json_schema_extra=_ui("Data"))
    max_epochs: int = Field(20, ge=1, le=1000, json_schema_extra=_ui("Optimization"))
    model_size: Literal["small", "medium"] = Field("small", json_schema_extra=_ui("Model"))
    lr: float = Field(1e-4, gt=0, le=1, json_schema_extra=_ui("Optimization"))
    weight_decay: float = Field(1e-5, ge=0, le=1, json_schema_extra=_ui("Optimization"))
    imagenet_dir: str = Field("./datasets/imagenette", title="ImageNette directory (downloaded if missing)",
                              json_schema_extra=_ui("Model"))


class DraemConfig(AnomalibCommonConfig):
    max_epochs: int = Field(20, ge=1, le=1000, json_schema_extra=_ui("Optimization"))
    enable_sspcab: bool = Field(False, json_schema_extra=_ui("Model"))
    sspcab_lambda: float = Field(0.1, ge=0, le=10, json_schema_extra=_ui("Model"))
    dtd_dir: str = Field("./datasets/dtd", title="DTD textures directory (downloaded if missing)",
                         json_schema_extra=_ui("Model"))
