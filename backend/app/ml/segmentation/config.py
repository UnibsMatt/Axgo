from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.ml.classification.config import EarlyStoppingConfig


def _ui(group: str) -> dict:
    return {"ui_group": group}


class SegAugmentationConfig(BaseModel):
    horizontal_flip: bool = True
    vertical_flip: bool = False
    rotation_degrees: float = Field(0.0, ge=0, le=180)
    color_jitter: float = Field(0.0, ge=0, le=1)


class SegEarlyStopping(EarlyStoppingConfig):
    monitor: Literal["val_loss", "val_mean_iou", "val_mean_dice"] = "val_loss"  # type: ignore[assignment]


class SegmentationConfig(BaseModel):
    image_size: int = Field(256, ge=32, le=2048, json_schema_extra=_ui("Data"))
    batch_size: int = Field(8, ge=1, le=256, json_schema_extra=_ui("Data"))
    val_split: float = Field(0.2, ge=0, le=0.5, json_schema_extra=_ui("Data"))
    num_workers: int = Field(2, ge=0, le=32, json_schema_extra=_ui("Data"))
    epochs: int = Field(30, ge=1, le=1000, json_schema_extra=_ui("Optimization"))
    learning_rate: float = Field(1e-3, gt=0, le=1, json_schema_extra=_ui("Optimization"))
    optimizer: Literal["adamw", "adam", "sgd"] = Field("adamw", json_schema_extra=_ui("Optimization"))
    weight_decay: float = Field(1e-4, ge=0, le=1, json_schema_extra=_ui("Optimization"))
    scheduler: Literal["none", "cosine", "step"] = Field("cosine", json_schema_extra=_ui("Optimization"))
    loss: Literal["cross_entropy", "dice", "cross_entropy_dice"] = Field("cross_entropy_dice",
                                                                         json_schema_extra=_ui("Optimization"))
    ignore_background_in_metrics: bool = Field(False, json_schema_extra=_ui("Metrics"))
    pretrained: bool = Field(True, title="Pretrained backbone (DeepLabV3)", json_schema_extra=_ui("Model"))
    mixed_precision: bool = Field(True, title="Mixed precision (CUDA only)", json_schema_extra=_ui("Model"))
    augmentation: SegAugmentationConfig = Field(default_factory=SegAugmentationConfig,
                                                json_schema_extra=_ui("Augmentation"))
    early_stopping: SegEarlyStopping = Field(default_factory=SegEarlyStopping, json_schema_extra=_ui("Early stopping"))
    seed: int = Field(42, ge=0, json_schema_extra=_ui("Reproducibility"))
