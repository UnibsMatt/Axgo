"""Abstract interfaces every model plugin implements.

A plugin = one ModelAdapter subclass registered with the ModelRegistry. The adapter declares
metadata (ModelInfo), a pydantic config model (whose JSON schema drives the dashboard forms),
and factories for its Trainer / Evaluator / Predictor / ExportSpec. Heavy frameworks (torch,
anomalib) must only be imported inside methods, so the API process can list models cheaply.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError

from app.core.exceptions import ValidationFailed
from app.ml.contracts.context import (
    EvaluationReport,
    ExportRequest,
    ExportResult,
    TrainContext,
    TrainOutcome,
)
from app.ml.contracts.types import Availability, DatasetIssue, ModelInfo, OutputSpec, TensorSpec
from app.ml.datasets.snapshot import DatasetSnapshot


class Trainer(ABC):
    @abstractmethod
    def fit(self, ctx: TrainContext) -> TrainOutcome: ...


class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, ctx: TrainContext, outcome: TrainOutcome) -> EvaluationReport: ...


class Predictor(ABC):
    """In-platform prediction on local files (used by evaluation and previews; not the runtime SDK)."""

    @abstractmethod
    def predict(self, images: list[Path]) -> list[dict[str, Any]]: ...


class Exporter(ABC):
    """Produces one export format. Generic exporters work from an ExportSpec; adapters may supply their own."""

    format: ClassVar[str]

    @abstractmethod
    def export(self, adapter: "ModelAdapter", request: ExportRequest) -> ExportResult: ...


@dataclass
class PreprocessingSpec:
    resize: tuple[int, int]
    normalization: dict[str, list[float]] | None = None
    scale: float = 1.0 / 255.0
    resize_mode: str = "stretch"
    interpolation: str = "bilinear"
    color_space: str = "RGB"

    def to_manifest(self) -> dict[str, Any]:
        return {
            "resize": list(self.resize),
            "resize_mode": self.resize_mode,
            "interpolation": self.interpolation,
            "scale": self.scale,
            "normalization": self.normalization,
        }


@dataclass
class PostprocessingSpec:
    type: str
    threshold: float | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_manifest(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type, "params": self.params}
        if self.threshold is not None:
            data["threshold"] = self.threshold
        return data


@dataclass
class ExportSpec:
    """A traceable torch module plus everything needed to describe it in a manifest."""

    module: Any  # torch.nn.Module in eval mode
    example_input: Any  # torch.Tensor with batch dim
    input: TensorSpec
    outputs: list[OutputSpec]
    preprocessing: PreprocessingSpec
    postprocessing: PostprocessingSpec
    classes: list[str] = field(default_factory=list)
    #: Extra info stored in the manifest's `extra` (e.g. architecture kwargs for state_dict reloads).
    extra: dict[str, Any] = field(default_factory=dict)
    dynamic_batch: bool = True
    opset: int = 17


class DatasetAdapter(ABC):
    """Turns a framework-independent DatasetSnapshot into what a framework needs (e.g. a folder layout)."""

    @abstractmethod
    def prepare(self, snapshot: DatasetSnapshot, target_dir: Path, **options: Any) -> Any: ...


class ModelAdapter(ABC):
    info: ClassVar[ModelInfo]
    config_model: ClassVar[type[BaseModel]]

    # ---- discovery ---------------------------------------------------------------------------
    @classmethod
    def availability(cls) -> Availability:
        """Report whether required dependencies are importable in *this* process."""
        return Availability(available=True)

    @classmethod
    def config_schema(cls) -> dict[str, Any]:
        return cls.config_model.model_json_schema()

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        return cls.config_model().model_dump(mode="json")

    @classmethod
    def describe(cls) -> dict[str, Any]:
        avail = cls.availability()
        return {
            **cls.info.model_dump(mode="json"),
            "key": cls.info.key,
            "availability": avail.model_dump(),
            "config_schema": cls.config_schema(),
            "default_config": cls.default_config(),
        }

    # ---- validation --------------------------------------------------------------------------
    @classmethod
    def validate_config(cls, params: dict[str, Any] | None) -> BaseModel:
        try:
            return cls.config_model.model_validate(params or {})
        except ValidationError as exc:
            raise ValidationFailed(
                f"Invalid configuration for {cls.info.key}",
                details=exc.errors(include_url=False, include_context=False),
            ) from exc

    @classmethod
    def validate_dataset(cls, dataset: DatasetSnapshot, config: BaseModel) -> list[DatasetIssue]:
        """Default checks driven by DatasetRequirements. Adapters can extend."""
        req = cls.info.dataset_requirements
        issues: list[DatasetIssue] = []
        if dataset.task != req.task.value:
            issues.append(DatasetIssue(severity="error", code="task_mismatch",
                                       message=f"Dataset task '{dataset.task}' incompatible with {req.task.value} models"))
            return issues
        usable = dataset.usable_samples()
        if len(usable) < req.min_images:
            issues.append(DatasetIssue(severity="error", code="too_few_images",
                                       message=f"Need at least {req.min_images} annotated images, found {len(usable)}"))
        if req.min_classes and len(dataset.classes) < req.min_classes:
            issues.append(DatasetIssue(severity="error", code="too_few_classes",
                                       message=f"Need at least {req.min_classes} classes, found {len(dataset.classes)}"))
        if req.min_images_per_class:
            counts = dataset.class_counts()
            for name in dataset.class_names:
                if counts.get(name, 0) < req.min_images_per_class:
                    issues.append(DatasetIssue(
                        severity="warning", code="class_imbalance",
                        message=f"Class '{name}' has {counts.get(name, 0)} images (recommended ≥ {req.min_images_per_class})"))
        if req.requires_normal_images and not [s for s in usable if s.anomaly_label == "normal"]:
            issues.append(DatasetIssue(severity="error", code="no_normal_images",
                                       message="Anomaly models need images labelled as normal"))
        if dataset.multi_label and not req.supports_multi_label:
            issues.append(DatasetIssue(severity="error", code="multi_label_unsupported",
                                       message=f"{cls.info.display_name} does not support multi-label datasets"))
        if req.requires_masks and not [s for s in usable if s.mask_path]:
            issues.append(DatasetIssue(severity="error", code="no_masks", message="This model requires masks"))
        return issues

    # ---- factories ---------------------------------------------------------------------------
    @abstractmethod
    def create_trainer(self, config: BaseModel) -> Trainer: ...

    def create_evaluator(self, config: BaseModel) -> Evaluator | None:
        return None

    def build_export_spec(self, checkpoint_path: Path, model_meta: dict[str, Any], config: BaseModel) -> ExportSpec:
        raise NotImplementedError(f"{self.info.key} does not provide a generic ExportSpec")

    def custom_exporters(self) -> dict[str, Exporter]:
        """Format -> Exporter overrides (e.g. framework-native exporters)."""
        return {}

    def supported_export_formats(self) -> list[str]:
        return list(self.info.export_formats)

    def estimate_vram_mb(self, config: BaseModel) -> int:
        return self.info.capabilities.estimated_vram_mb
