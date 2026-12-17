"""Shared value types for the ML engine. No framework imports here."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ModelFamily(str, Enum):
    CLASSIFICATION = "classification"
    ANOMALY = "anomaly"
    SEGMENTATION = "segmentation"


class ExportFormat(str, Enum):
    ONNX = "onnx"
    TORCHSCRIPT = "torchscript"
    STATE_DICT = "pytorch_state_dict"
    LIGHTNING_CHECKPOINT = "lightning_checkpoint"
    OPENVINO = "openvino"


#: Formats the vision-runtime package can load (others are platform-only artifacts).
RUNTIME_LOADABLE_FORMATS = {ExportFormat.ONNX.value, ExportFormat.TORCHSCRIPT.value, ExportFormat.STATE_DICT.value}


class TensorSpec(BaseModel):
    name: str
    shape: list[int | str]
    dtype: str = "float32"
    description: str = ""


class OutputSpec(BaseModel):
    name: str
    kind: str
    shape: list[int | str] | None = None
    description: str = ""


class DatasetRequirements(BaseModel):
    task: ModelFamily
    min_images: int = 1
    min_images_per_class: int = 0
    min_classes: int = 0
    requires_masks: bool = False
    supports_masks: bool = False
    requires_normal_images: bool = False
    supports_multi_label: bool = False
    notes: str = ""


class TrainingCapabilities(BaseModel):
    supports_cpu: bool = True
    supports_gpu: bool = True
    epoch_based: bool = True
    supports_early_stopping: bool = False
    supports_pretrained: bool = False
    supports_mixed_precision: bool = False
    supports_cancellation: bool = True
    estimated_vram_mb: int = 2048
    cpu_feasible: bool = True
    notes: str = ""


class ModelInfo(BaseModel):
    family: ModelFamily
    name: str
    display_name: str
    framework: str
    description: str = ""
    tasks: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    export_formats: list[str] = Field(default_factory=list)
    default_export_format: str = ExportFormat.ONNX.value
    dataset_requirements: DatasetRequirements
    capabilities: TrainingCapabilities = Field(default_factory=TrainingCapabilities)
    evaluation_metrics: list[str] = Field(default_factory=list)
    input_spec: TensorSpec
    output_spec: list[OutputSpec] = Field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.family.value}/{self.name}"


class Availability(BaseModel):
    available: bool
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class DatasetIssue(BaseModel):
    severity: str  # "error" | "warning"
    message: str
    code: str = "dataset"
