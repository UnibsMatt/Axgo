"""Pydantic request/response schemas for API v1 (mirrors docs/api.md)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")
TaskType = Literal["classification", "anomaly", "segmentation"]
Split = Literal["train", "val", "test", "unassigned"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    offset: int
    limit: int


# ---- projects ------------------------------------------------------------------------------
class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    task_type: TaskType
    multi_label: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    multi_label: bool | None = None
    metadata: dict[str, Any] | None = None


class ProjectOut(BaseModel):
    id: str
    name: str
    description: str
    task_type: TaskType
    multi_label: bool
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    stats: dict[str, int] = Field(default_factory=dict)


class ClassCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    description: str = ""


class ClassUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    description: str | None = None


class ClassOut(ORM):
    id: str
    project_id: str
    name: str
    color: str
    index: int
    description: str


# ---- datasets ------------------------------------------------------------------------------
class DatasetCreate(BaseModel):
    project_id: str
    name: str = Field(min_length=1, max_length=200)
    description: str = ""


class DatasetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None


class DatasetVersionOut(ORM):
    id: str
    dataset_id: str
    version: int
    note: str
    item_count: int
    stats: dict[str, Any]
    created_at: datetime


class DatasetOut(BaseModel):
    id: str
    project_id: str
    name: str
    description: str
    created_at: datetime
    item_count: int
    stats: dict[str, Any]
    latest_version: DatasetVersionOut | None


class AnnotationOut(BaseModel):
    id: str
    item_id: str
    dataset_id: str
    status: str
    labels: list[str]
    anomaly_label: str | None
    defect_category: str | None
    has_mask: bool
    mask_url: str | None
    mask_revision: int
    updated_at: datetime


class DatasetItemOut(BaseModel):
    id: str
    dataset_id: str
    original_name: str
    width: int
    height: int
    size_bytes: int
    split: Split
    created_at: datetime
    image_url: str
    thumbnail_url: str
    annotation: AnnotationOut | None


class UploadReport(BaseModel):
    added: int = 0
    duplicates: int = 0
    skipped: list[dict[str, str]] = Field(default_factory=list)
    labels_created: list[str] = Field(default_factory=list)
    annotations_imported: int = 0


class SplitRequest(BaseModel):
    train: float = Field(0.7, ge=0, le=1)
    val: float = Field(0.2, ge=0, le=1)
    test: float = Field(0.1, ge=0, le=1)
    seed: int = 42
    only_unassigned: bool = False
    stratify: bool = True


class ItemSplitRequest(BaseModel):
    item_ids: list[str] = Field(min_length=1)
    split: Split


class ItemIds(BaseModel):
    item_ids: list[str] = Field(min_length=1)


class VersionCreate(BaseModel):
    note: str = ""


# ---- annotations ---------------------------------------------------------------------------
class AnnotationUpsert(BaseModel):
    item_id: str
    labels: list[str] | None = None
    anomaly_label: Literal["normal", "anomalous"] | None = None
    defect_category: str | None = None
    status: Literal["unannotated", "annotated", "partial"] | None = None
    clear_anomaly_label: bool = False


class AnnotationBulk(BaseModel):
    item_ids: list[str] = Field(min_length=1)
    labels: list[str] | None = None
    mode: Literal["set", "add", "remove"] = "set"
    anomaly_label: Literal["normal", "anomalous"] | None = None
    status: Literal["unannotated", "annotated", "partial"] | None = None


# ---- training ------------------------------------------------------------------------------
class HardwareRequest(BaseModel):
    device: str = Field("auto", pattern=r"^(auto|cpu|cuda(:[0-9]+)?)$")


class TrainingRequest(BaseModel):
    project_id: str
    dataset_version_id: str
    family: TaskType
    architecture: str
    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    hardware: HardwareRequest = Field(default_factory=HardwareRequest)
    export_formats: list[str] = Field(default_factory=list)


class Issue(BaseModel):
    severity: str
    message: str
    code: str = ""


class ValidationResult(BaseModel):
    valid: bool
    issues: list[Issue]
    params: dict[str, Any]
    device: dict[str, Any]


class JobOut(BaseModel):
    id: str
    project_id: str
    kind: str
    status: str
    family: str
    architecture: str
    name: str
    dataset_version_id: str | None
    config: dict[str, Any]
    device: str | None
    worker: str | None
    progress: dict[str, Any]
    latest_metrics: dict[str, Any]
    error: str | None
    cancel_requested: bool
    retry_of: str | None
    model_id: str | None
    export_id: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None
    resources: dict[str, Any]


class LogsOut(BaseModel):
    lines: list[str]
    next_offset: int


class MetricPoint(BaseModel):
    epoch: int | None
    step: int | None
    phase: str
    values: dict[str, float]
    timestamp: datetime


class MetricsOut(BaseModel):
    history: list[MetricPoint]


class CheckpointOut(BaseModel):
    name: str
    size_bytes: int
    epoch: int | None
    metadata: dict[str, Any]
    created_at: datetime


# ---- models --------------------------------------------------------------------------------
class ExportOut(BaseModel):
    id: str
    model_id: str
    format: str
    status: str
    job_id: str | None
    manifest: dict[str, Any] | None
    validation: dict[str, Any] | None
    error: str | None
    created_at: datetime
    download_url: str | None
    files: list[dict[str, Any]]


class ModelOut(BaseModel):
    id: str
    project_id: str
    job_id: str | None
    name: str
    family: str
    architecture: str
    framework: str
    version: int
    dataset_version_id: str | None
    config: dict[str, Any]
    metrics: dict[str, Any]
    evaluation: dict[str, Any] | None
    history: list[dict[str, Any]] = Field(default_factory=list)
    status: str
    model_meta: dict[str, Any]
    created_at: datetime
    artifact_prefix: str
    supported_export_formats: list[str]
    exports: list[ExportOut]


class ModelUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    status: Literal["staged", "production", "archived"] | None = None


class ExportCreate(BaseModel):
    format: str
    options: dict[str, Any] = Field(default_factory=dict)


class ArtifactOut(BaseModel):
    key: str
    name: str
    size_bytes: int
    download_url: str


class CompareOut(BaseModel):
    models: list[ModelOut]
    metric_keys: list[str]
