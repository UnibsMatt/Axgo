"""Job execution (runs inside worker processes; inline-thread in dev/tests).

Bridges persistence (jobs, models, exports) and the framework-agnostic ML engine.
"""
from __future__ import annotations

import json
import logging
import traceback
from pathlib import Path
from typing import Any

from app.core.exceptions import PlatformError, ValidationFailed
from app.infrastructure.gpu_allocator import Lease, NoDeviceAvailable, wait_for_device
from app.ml.contracts import JobCancelled, RunWorkspace
from app.ml.datasets.snapshot import DatasetSnapshot
from app.ml.engine import TrainingEngine
from app.ml.exporters.manifest import manifest_base
from app.models import DatasetVersion, Job, ModelExport, ModelVersion, utcnow
from app.services.serializers import export_out, job_out
from app.storage import StorageKeys

logger = logging.getLogger(__name__)


class DeviceBusy(Exception):
    """Raised (non-blocking mode) when no GPU is free; Celery retries the task later."""


class JobRunner:
    def __init__(self, container) -> None:
        self.c = container
        self._engine: TrainingEngine | None = None

    @property
    def engine(self) -> TrainingEngine:
        if self._engine is None:
            self._engine = TrainingEngine(self.c.registry)
        return self._engine

    # ---- helpers ------------------------------------------------------------------------
    def _update(self, job_id: str, **fields: Any) -> Job | None:
        with self.c.db.session() as s:
            job = s.get(Job, job_id)
            if job is None:
                return None
            for k, v in fields.items():
                setattr(job, k, v)
            s.flush()
            payload = job_out(job).model_dump(mode="json")
        self.c.events.publish("job.status", payload)
        return job

    def _load(self, job_id: str) -> Job | None:
        with self.c.db.session() as s:
            return s.get(Job, job_id)

    # ---- entrypoint ---------------------------------------------------------------------
    def run(self, job_id: str, blocking_gpu_wait: bool = False) -> None:
        job = self._load(job_id)
        if job is None:
            logger.warning("Job %s vanished before execution", job_id)
            return
        if job.status not in ("queued", "pending"):
            logger.info("Skipping job %s in status %s", job_id, job.status)
            return
        if job.kind == "export":
            self._run_export(job)
        else:
            self._run_training(job, blocking_gpu_wait)

    # ---- training -----------------------------------------------------------------------
    def _acquire(self, job: Job, blocking: bool) -> Lease:
        requested = (job.config.get("hardware") or {}).get("device", "auto")
        adapter_cls = self.c.registry.get(job.family, job.architecture)
        required = adapter_cls.info.capabilities.estimated_vram_mb
        try:
            return self.c.gpu_allocator.acquire(requested, job.id, required)
        except NoDeviceAvailable as exc:
            self._update(job.id, status="pending", worker=self.c.worker_name,
                         progress={**(job.progress or {}), "message": str(exc)})
            if not blocking:
                raise DeviceBusy(str(exc)) from exc

            def on_wait(msg: str) -> None:
                current = self._load(job.id)
                if current is None or current.status == "cancelled" or current.cancel_requested:
                    raise JobCancelled("cancelled while waiting for a GPU")

            return wait_for_device(self.c.gpu_allocator, requested, job.id, required, timeout_s=24 * 3600,
                                   on_wait=on_wait)

    def _run_training(self, job: Job, blocking_gpu_wait: bool) -> None:
        from app.workers.reporter import DbReporter

        storage = self.c.storage
        self._update(job.id, status="pending", worker=self.c.worker_name,
                     progress={"message": "Acquiring device"})
        try:
            lease = self._acquire(job, blocking_gpu_wait)
        except DeviceBusy:
            raise
        except JobCancelled:
            self._update(job.id, status="cancelled", finished_at=utcnow())
            return
        except Exception as exc:
            self._update(job.id, status="failed", error=str(exc), finished_at=utcnow())
            return

        run_prefix = job.run_prefix or StorageKeys.run(job.project_id, job.id)
        workspace = RunWorkspace(storage.local_dir(run_prefix))
        reporter = DbReporter(self.c, job.id, workspace.logs_dir / "train.log", run_prefix)
        current = self._update(job.id, status="running", device=lease.device, started_at=utcnow(),
                               run_prefix=run_prefix, progress={"message": "Preparing dataset"})
        if current is None or current.cancel_requested:
            self.c.gpu_allocator.release(lease)
            reporter.close()
            self._update(job.id, status="cancelled", finished_at=utcnow())
            return
        reporter.log(lease.reason or f"Device {lease.device}")
        try:
            with self.c.db.session() as s:
                version = s.get(DatasetVersion, job.dataset_version_id)
                if version is None:
                    raise ValidationFailed("Dataset version no longer exists")
                manifest = json.loads(storage.get_text(version.manifest_key))
            snapshot = DatasetSnapshot.from_manifest(manifest, storage.materialize)
            result = self.engine.train(
                job_id=job.id, family=job.family, architecture=job.architecture,
                params=job.config.get("params"), dataset=snapshot, workspace=workspace, device=lease.device,
                reporter=reporter)
            storage.sync_dir(workspace.root, run_prefix)
            model = self._register_model(job, result, manifest)
            reporter.log(f"Registered model {model.name} v{model.version} ({model.id})")
            self._update(job.id, model_id=model.id)
            for fmt in job.config.get("export_formats") or []:
                reporter.progress(message=f"Exporting {fmt}")
                self._auto_export(model.id, fmt, reporter)
            self._update(job.id, status="completed", finished_at=utcnow(),
                         progress={**reporter._progress, "percent": 100, "message": "Completed"},
                         resources={**(self._load(job.id).resources or {}), "duration_s": result.duration_s})
        except JobCancelled:
            reporter.log("Training cancelled", "warning")
            self._update(job.id, status="cancelled", finished_at=utcnow(),
                         progress={**reporter._progress, "message": "Cancelled"})
        except PlatformError as exc:
            reporter.log(f"Failed: {exc.message} {exc.details or ''}", "error")
            self._update(job.id, status="failed", finished_at=utcnow(),
                         error=exc.message + (f": {json.dumps(exc.details, default=str)}" if exc.details else ""))
        except BaseException as exc:  # includes SystemExit from SIGTERM in Celery children
            reporter.log(traceback.format_exc(), "error")
            job_now = self._load(job.id)
            cancelled = job_now is not None and job_now.cancel_requested
            self._update(job.id, status="cancelled" if cancelled else "failed", finished_at=utcnow(),
                         error=None if cancelled else f"{type(exc).__name__}: {exc}")
            if not isinstance(exc, Exception):
                raise
        finally:
            self.c.gpu_allocator.release(lease)
            reporter.close()
            try:
                from app.ml.common.torch_utils import release_memory

                release_memory()
            except Exception:  # pragma: no cover
                pass

    def _register_model(self, job: Job, result, manifest: dict[str, Any]) -> ModelVersion:
        storage = self.c.storage
        adapter_cls = self.c.registry.get(job.family, job.architecture)
        name = job.config.get("name") or job.architecture
        with self.c.db.session() as s:
            from app.repositories import ModelRepo

            version = ModelRepo(s).next_version(job.project_id, name)
            prefix = StorageKeys.model(job.project_id, job.family, job.architecture, version)
            if storage.exists(prefix):  # leftovers of a deleted model with the same number
                storage.delete_prefix(prefix)
            ckpt = result.outcome.checkpoint_path
            ckpt_key = storage.put_file(f"{prefix}/checkpoint/{ckpt.name}", ckpt)
            evaluation = None
            if result.evaluation is not None:
                ev = result.evaluation
                evaluation = {"split": ev.split, "metrics": ev.metrics, "details": ev.details,
                              "num_samples": ev.num_samples}
            meta = {**result.outcome.model_meta, "epochs_completed": result.outcome.epochs_completed,
                    "dataset": {"id": manifest.get("dataset_id"), "version": manifest.get("version")}}
            storage.put_text(f"{prefix}/model_metadata.json", json.dumps({
                "name": name, "family": job.family, "architecture": job.architecture,
                "framework": adapter_cls.info.framework, "version": version, "job_id": job.id,
                "config": result.config, "metrics": result.outcome.metrics, "evaluation": evaluation,
                "model_meta": meta}, indent=2, default=str))
            m = ModelVersion(project_id=job.project_id, job_id=job.id, name=name, family=job.family,
                             architecture=job.architecture, framework=adapter_cls.info.framework, version=version,
                             dataset_version_id=job.dataset_version_id, config=result.config,
                             metrics=_jsonable(result.outcome.metrics), evaluation=_jsonable(evaluation),
                             history=_jsonable(result.outcome.history), model_meta=_jsonable(meta),
                             checkpoint_key=ckpt_key, artifact_prefix=prefix, status="staged")
            s.add(m)
            s.flush()
            return m

    def _auto_export(self, model_id: str, fmt: str, reporter) -> None:
        with self.c.db.session() as s:
            export = ModelExport(model_id=model_id, format=fmt, status="pending")
            s.add(export)
            s.flush()
            export_id = export.id
        reporter.log(f"Exporting {fmt}")
        ok = self._export(export_id)
        reporter.log(f"Export {fmt}: {'completed' if ok else 'failed'}", "info" if ok else "error")

    # ---- export -------------------------------------------------------------------------
    def _run_export(self, job: Job) -> None:
        self._update(job.id, status="running", worker=self.c.worker_name, device="cpu", started_at=utcnow(),
                     progress={"message": f"Exporting {job.config.get('format')}"})
        ok = self._export(job.export_id or "")
        with self.c.db.session() as s:
            export = s.get(ModelExport, job.export_id)
            error = export.error if export else "export record missing"
        self._update(job.id, status="completed" if ok else "failed", finished_at=utcnow(),
                     error=None if ok else error, progress={"percent": 100 if ok else None,
                                                            "message": "Completed" if ok else "Failed"})

    def _export(self, export_id: str) -> bool:
        storage = self.c.storage
        with self.c.db.session() as s:
            export = s.get(ModelExport, export_id)
            if export is None:
                return False
            model = s.get(ModelVersion, export.model_id)
            export.status = "running"
            s.flush()
            self.c.events.publish("export.status", export_out(export).model_dump(mode="json"))
            fmt, options = export.format, dict(export.options or {})
            info = {"project_id": model.project_id, "family": model.family, "architecture": model.architecture,
                    "version": model.version, "name": model.name, "framework": model.framework, "id": model.id,
                    "checkpoint_key": model.checkpoint_key, "model_meta": model.model_meta, "config": model.config,
                    "metrics": model.metrics, "evaluation": model.evaluation, "job_id": model.job_id,
                    "dataset_version_id": model.dataset_version_id}
        prefix = StorageKeys.export(info["project_id"], info["family"], info["architecture"], info["version"], fmt)
        try:
            out_dir = storage.local_dir(prefix)
            metrics = dict(info["metrics"] or {})
            metrics.update((info["evaluation"] or {}).get("metrics", {}) if info["evaluation"] else {})
            base = manifest_base(model_id=info["id"], model_version=info["version"], name=info["name"],
                                 task=info["family"], framework=info["framework"], architecture=info["architecture"],
                                 training={"job_id": info["job_id"], "dataset_version_id": info["dataset_version_id"],
                                           "config": info["config"]}, metrics=metrics)
            result, bundle = self.engine.export(
                family=info["family"], architecture=info["architecture"], fmt=fmt,
                checkpoint_path=storage.materialize(info["checkpoint_key"]), model_meta=info["model_meta"],
                params=info["config"], output_dir=Path(out_dir), manifest_base=base, options=options,
                schemas_dir=self.c.settings.schemas_dir)
            storage.sync_dir(Path(out_dir), prefix)
            bundle_key = storage.put_file(f"{prefix}.zip", bundle)
            files = [{"name": f.name, "size_bytes": f.stat().st_size} for f in result.files if f.exists()]
            with self.c.db.session() as s:
                export = s.get(ModelExport, export_id)
                export.status, export.artifact_prefix, export.bundle_key = "completed", prefix, bundle_key
                export.manifest, export.validation, export.files = result.manifest, _jsonable(result.validation), files
                export.error = None
                s.flush()
                self.c.events.publish("export.status", export_out(export).model_dump(mode="json"))
            return True
        except Exception as exc:
            logger.exception("Export %s failed", export_id)
            message = exc.message if isinstance(exc, PlatformError) else f"{type(exc).__name__}: {exc}"
            if isinstance(exc, PlatformError) and exc.details:
                message += f" {json.dumps(exc.details, default=str)}"
            with self.c.db.session() as s:
                export = s.get(ModelExport, export_id)
                if export is not None:
                    export.status, export.error = "failed", message
                    s.flush()
                    self.c.events.publish("export.status", export_out(export).model_dump(mode="json"))
            return False


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str)) if value is not None else None
