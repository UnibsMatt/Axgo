"""Training / export engine: the framework-agnostic orchestration of adapters.

Independent of FastAPI, the database and the queue. Workers call it with a DatasetSnapshot,
a RunWorkspace and a Reporter; scripts and tests can call it directly.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.core.exceptions import ValidationFailed
from app.ml.contracts import (
    DatasetIssue,
    EvaluationReport,
    ExportRequest,
    ExportResult,
    ModelAdapter,
    Reporter,
    RunWorkspace,
    TrainContext,
    TrainOutcome,
)
from app.ml.datasets.snapshot import DatasetSnapshot
from app.ml.registry import ModelRegistry, get_registry

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    outcome: TrainOutcome
    evaluation: EvaluationReport | None
    config: dict[str, Any]
    duration_s: float
    issues: list[DatasetIssue] = field(default_factory=list)


class TrainingEngine:
    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.registry = (registry or get_registry()).discover()

    # ---- validation ----------------------------------------------------------------------
    def resolve(self, family: str, architecture: str, *, require_available: bool = True) -> ModelAdapter:
        return self.registry.create(family, architecture, require_available=require_available)

    def validate(self, family: str, architecture: str, params: dict[str, Any] | None,
                 dataset: DatasetSnapshot | None = None) -> tuple[BaseModel, list[DatasetIssue]]:
        adapter_cls = self.registry.get(family, architecture)
        config = adapter_cls.validate_config(params)
        issues = adapter_cls.validate_dataset(dataset, config) if dataset is not None else []
        return config, issues

    # ---- training ------------------------------------------------------------------------
    def train(self, *, job_id: str, family: str, architecture: str, params: dict[str, Any] | None,
              dataset: DatasetSnapshot, workspace: RunWorkspace, device: str, reporter: Reporter,
              evaluate: bool = True) -> TrainingResult:
        started = time.time()
        adapter = self.resolve(family, architecture)
        config, issues = self.validate(family, architecture, params, dataset)
        for issue in issues:
            reporter.log(f"[dataset {issue.severity}] {issue.message}", "warning" if issue.severity == "warning" else "error")
        errors = [i for i in issues if i.severity == "error"]
        if errors:
            raise ValidationFailed("Dataset is not valid for this model", details=[i.model_dump() for i in errors])

        (workspace.root / "config.json").write_text(json.dumps({
            "job_id": job_id, "family": family, "architecture": architecture, "device": device,
            "params": config.model_dump(mode="json"), "dataset_id": dataset.dataset_id,
            "dataset_version": dataset.version}, indent=2))
        ctx = TrainContext(job_id=job_id, config=config, dataset=dataset, workspace=workspace, device=device,
                           reporter=reporter, seed=int(getattr(config, "seed", 42)))
        reporter.log(f"Training {family}/{architecture} (job {job_id})")
        outcome = adapter.create_trainer(config).fit(ctx)
        reporter.check_cancelled()

        evaluation = None
        evaluator = adapter.create_evaluator(config) if evaluate else None
        if evaluator is not None:
            reporter.progress(message="Evaluating")
            evaluation = evaluator.evaluate(ctx, outcome)
            reporter.metrics({f"eval_{k}": v for k, v in evaluation.metrics.items()}, phase="evaluation")
            reporter.log(f"Evaluation on {evaluation.split}: " +
                         ", ".join(f"{k}={v:.4f}" for k, v in evaluation.metrics.items()))
        (workspace.root / "metrics.json").write_text(json.dumps({
            "best": outcome.metrics, "history": outcome.history,
            "evaluation": evaluation.__dict__ if evaluation else None}, indent=2, default=str))
        return TrainingResult(outcome=outcome, evaluation=evaluation, config=config.model_dump(mode="json"),
                              duration_s=time.time() - started, issues=issues)

    # ---- export --------------------------------------------------------------------------
    def export(self, *, family: str, architecture: str, fmt: str, checkpoint_path: Path, model_meta: dict[str, Any],
               params: dict[str, Any], output_dir: Path, manifest_base: dict[str, Any],
               options: dict[str, Any] | None = None, schemas_dir: Path | None = None) -> tuple[ExportResult, Path]:
        """Export, validate the manifest, write manifest.json/metadata.json and a zip bundle. Returns (result, zip)."""
        from app.ml.exporters.generic import resolve_exporter
        from app.ml.exporters.manifest import validate_manifest

        adapter = self.resolve(family, architecture)
        config = adapter.validate_config(params)
        exporter = resolve_exporter(adapter, fmt)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        request = ExportRequest(format=fmt, checkpoint_path=checkpoint_path, output_dir=output_dir,
                                model_meta=model_meta, config=config, manifest_base=manifest_base,
                                options=options or {})
        result = exporter.export(adapter, request)
        files = list(result.files)
        if result.manifest is not None:
            validate_manifest(result.manifest, schemas_dir)
            result.validation.setdefault("checks", []).append(
                {"name": "manifest_schema", "passed": True, "message": f"manifest_version {result.manifest['manifest_version']}"})
            manifest_path = output_dir / "manifest.json"
            manifest_path.write_text(json.dumps(result.manifest, indent=2))
            files.append(manifest_path)
        metadata = output_dir / "metadata.json"
        metadata.write_text(json.dumps({"family": family, "architecture": architecture, "format": fmt,
                                        "config": config.model_dump(mode="json"), "model_meta": model_meta,
                                        "validation": result.validation}, indent=2, default=str))
        files.append(metadata)
        bundle = output_dir.parent / f"{output_dir.name}.zip"
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f.name)
        result.files = files
        return result, bundle
