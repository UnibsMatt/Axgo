"""Runtime context passed from the orchestration layer into trainers / evaluators / exporters.

The ML engine never talks to the database, the queue or FastAPI. It receives:
  * a validated config,
  * a DatasetSnapshot whose samples point to local files,
  * a RunWorkspace (local directories the orchestrator will persist),
  * a Reporter for logs/metrics/progress/cancellation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from app.ml.datasets.snapshot import DatasetSnapshot


class JobCancelled(Exception):
    """Raised from Reporter.check_cancelled() to unwind a training loop cooperatively."""


class Reporter(Protocol):
    def log(self, message: str, level: str = "info") -> None: ...

    def metrics(self, values: dict[str, float], *, epoch: int | None = None, step: int | None = None,
                phase: str = "train") -> None: ...

    def progress(self, *, epoch: int | None = None, total_epochs: int | None = None, step: int | None = None,
                 total_steps: int | None = None, message: str | None = None) -> None: ...

    def checkpoint(self, path: Path, metadata: dict[str, Any] | None = None) -> None: ...

    def check_cancelled(self) -> None: ...


class ConsoleReporter:
    """Reporter for scripts and tests: logs to Python logging, keeps history in memory."""

    def __init__(self, cancel_after_steps: int | None = None) -> None:
        self.logger = logging.getLogger("ml.console")
        self.history: list[dict[str, Any]] = []
        self.logs: list[str] = []
        self.checkpoints: list[Path] = []
        self._calls = 0
        self._cancel_after = cancel_after_steps

    def log(self, message: str, level: str = "info") -> None:
        self.logs.append(message)
        getattr(self.logger, level if level in ("debug", "info", "warning", "error") else "info")(message)

    def metrics(self, values, *, epoch=None, step=None, phase="train") -> None:
        self.history.append({"epoch": epoch, "step": step, "phase": phase, **values})

    def progress(self, **kwargs) -> None:
        pass

    def checkpoint(self, path, metadata=None) -> None:
        self.checkpoints.append(Path(path))

    def check_cancelled(self) -> None:
        self._calls += 1
        if self._cancel_after is not None and self._calls > self._cancel_after:
            raise JobCancelled("cancelled by test")


@dataclass
class RunWorkspace:
    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        for d in (self.checkpoints_dir, self.logs_dir, self.data_dir, self.artifacts_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"


@dataclass
class TrainContext:
    job_id: str
    config: BaseModel
    dataset: DatasetSnapshot
    workspace: RunWorkspace
    device: str
    reporter: Reporter
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainOutcome:
    """Everything needed later to evaluate/export a trained model, without re-reading the job."""

    checkpoint_path: Path
    metrics: dict[str, float]
    history: list[dict[str, Any]] = field(default_factory=list)
    #: Adapter-specific info needed to rebuild the model (classes, image size, thresholds...)
    model_meta: dict[str, Any] = field(default_factory=dict)
    epochs_completed: int = 0


@dataclass
class EvaluationReport:
    split: str
    metrics: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)
    num_samples: int = 0


@dataclass
class ExportRequest:
    format: str
    checkpoint_path: Path
    output_dir: Path
    model_meta: dict[str, Any]
    config: BaseModel
    manifest_base: dict[str, Any]
    device: str = "cpu"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExportResult:
    format: str
    files: list[Path]
    manifest: dict[str, Any] | None
    validation: dict[str, Any]
    model_file: Path | None = None
