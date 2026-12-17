"""Classification training configuration. Its JSON schema renders the dashboard training form."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


def _ui(group: str, **extra) -> dict:
    return {"ui_group": group, **extra}


class AugmentationConfig(BaseModel):
    horizontal_flip: bool = Field(True, title="Horizontal flip")
    vertical_flip: bool = Field(False, title="Vertical flip")
    rotation_degrees: float = Field(0.0, ge=0, le=180, title="Random rotation (°)")
    color_jitter: float = Field(0.0, ge=0, le=1, title="Color jitter strength")
    random_resized_crop: bool = Field(False, title="Random resized crop")


class EarlyStoppingConfig(BaseModel):
    enabled: bool = True
    patience: int = Field(5, ge=1, le=100)
    monitor: Literal["val_loss", "val_accuracy", "val_f1"] = "val_loss"
    min_delta: float = Field(0.0, ge=0)


class CheckpointConfig(BaseModel):
    save_best: bool = Field(True, title="Keep best checkpoint (by early-stopping monitor)")
    save_every_n_epochs: int = Field(0, ge=0, title="Periodic checkpoint every N epochs (0 = off)")


class ClassificationConfig(BaseModel):
    image_size: int = Field(224, ge=32, le=1024, title="Image size (px)", json_schema_extra=_ui("Data"))
    batch_size: int = Field(16, ge=1, le=1024, json_schema_extra=_ui("Data"))
    val_split: float = Field(0.2, ge=0.0, le=0.5, title="Validation split (for unassigned images)",
                             json_schema_extra=_ui("Data"))
    num_workers: int = Field(2, ge=0, le=32, title="Data loader workers", json_schema_extra=_ui("Data"))
    epochs: int = Field(20, ge=1, le=1000, json_schema_extra=_ui("Optimization"))
    learning_rate: float = Field(1e-3, gt=0, le=1, json_schema_extra=_ui("Optimization"))
    optimizer: Literal["adamw", "adam", "sgd"] = Field("adamw", json_schema_extra=_ui("Optimization"))
    weight_decay: float = Field(1e-4, ge=0, le=1, json_schema_extra=_ui("Optimization"))
    momentum: float = Field(0.9, ge=0, le=1, title="Momentum (SGD)", json_schema_extra=_ui("Optimization"))
    scheduler: Literal["none", "cosine", "step"] = Field("cosine", json_schema_extra=_ui("Optimization"))
    loss: Literal["cross_entropy", "label_smoothing_cross_entropy", "bce_with_logits"] = Field(
        "cross_entropy", description="bce_with_logits is used automatically for multi-label datasets",
        json_schema_extra=_ui("Optimization"))
    label_smoothing: float = Field(0.1, ge=0, le=0.5, json_schema_extra=_ui("Optimization"))
    pretrained: bool = Field(True, title="Use pretrained weights (transfer learning)", json_schema_extra=_ui("Model"))
    freeze_backbone: bool = Field(False, title="Freeze backbone (train head only)", json_schema_extra=_ui("Model"))
    dropout: float = Field(0.2, ge=0, le=0.9, title="Head dropout", json_schema_extra=_ui("Model"))
    mixed_precision: bool = Field(True, title="Mixed precision (CUDA only)", json_schema_extra=_ui("Model"))
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig, json_schema_extra=_ui("Augmentation"))
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig,
                                                json_schema_extra=_ui("Early stopping"))
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig, json_schema_extra=_ui("Checkpoints"))
    multi_label_threshold: float = Field(0.5, gt=0, lt=1, json_schema_extra=_ui("Model"))
    seed: int = Field(42, ge=0, json_schema_extra=_ui("Reproducibility"))
