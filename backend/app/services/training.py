"""Training job orchestration from the API side: validate, submit, cancel, retry, logs, metrics.

No training code runs here: jobs go to the JobQueue and are executed by workers (app.workers.runner).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.container import Container
from app.core.exceptions import ConflictError, NotFoundError, ValidationFailed
from app.ml.datasets.snapshot import DatasetSnapshot
from app.models import Job, utcnow
from app.repositories import DatasetRepo, JobRepo, ProjectRepo, VersionRepo
from app.schemas import Issue, MetricPoint, TrainingRequest, ValidationResult
from app.services.monitoring import MonitoringService
from app.services.serializers import job_out
from app.storage import StorageKeys

ACTIVE = ("queued", "pending", "running")
FINISHED = ("completed", "failed", "cancelled")


class TrainingService:
    def __init__(self, session: Session, container: Container) -> None:
        self.s, self.c = session, container
        self.jobs, self.projects = JobRepo(session), ProjectRepo(session)
        self.versions, self.datasets = VersionRepo(session), DatasetRepo(session)

    # ---- validation ---------------------------------------------------------------------
    def validate(self, req: TrainingRequest) -> ValidationResult:
        project = self.projects.require(req.project_id)
        version = self.versions.require(req.dataset_version_id)
        dataset = self.datasets.require(version.dataset_id)
        issues: list[Issue] = []
        if dataset.project_id != project.id:
            raise ValidationFailed("Dataset version does not belong to this project")
        if req.family != project.task_type:
            issues.append(Issue(severity="error", code="family_mismatch",
                                message=f"Project is '{project.task_type}' but model family is '{req.family}'"))
        adapter_cls = self.c.registry.get(req.family, req.architecture)
        config = adapter_cls.validate_config(req.params)  # raises 422 with field errors
        manifest = json.loads(self.c.storage.get_text(version.manifest_key))
        snapshot = DatasetSnapshot.from_manifest(manifest, lambda key: Path(key))
        issues += [Issue(**i.model_dump()) for i in adapter_cls.validate_dataset(snapshot, config)]
        bad_formats = [f for f in req.export_formats if f not in adapter_cls.info.export_formats]
        if bad_formats:
            issues.append(Issue(severity="error", code="export_format",
                                message=f"Unsupported export format(s) {bad_formats}; "
                                        f"supported: {adapter_cls.info.export_formats}"))
        availability = MonitoringService(self.s, self.c).model_availability(adapter_cls.info.key)
        if not availability["available"]:
            issues.append(Issue(severity="error", code="unavailable",
                                message=f"{adapter_cls.info.display_name} is not available on any worker: "
                                        f"{availability['reason']}"))
        device = self._device_hint(req.hardware.device, adapter_cls.info.capabilities)
        if device.get("warning"):
            issues.append(Issue(severity="warning", code="device", message=device["warning"]))
        if device.get("error"):
            issues.append(Issue(severity="error", code="device", message=device["error"]))
        return ValidationResult(valid=not any(i.severity == "error" for i in issues), issues=issues,
                                params=config.model_dump(mode="json"), device=device)

    def _device_hint(self, requested: str, caps) -> dict[str, Any]:
        hw = MonitoringService(self.s, self.c).hardware()
        summary = hw["summary"]
        out: dict[str, Any] = {"requested": requested}
        if requested == "cpu" or (requested == "auto" and not summary["gpu_available"]):
            out["resolved_hint"] = "cpu"
            out["message"] = "Training will run on CPU."
            if not caps.cpu_feasible:
                out["warning"] = "This model is very slow on CPU; a GPU is strongly recommended."
            elif requested == "auto":
                out["warning"] = summary["message"]
        elif requested.startswith("cuda") and requested != "auto" and requested not in summary["device_options"] \
                and requested != "cuda":
            out["error"] = f"Device {requested} is not available on any worker ({summary['device_options']})"
        else:
            out["resolved_hint"] = requested if requested != "auto" else "cuda"
            out["message"] = summary["message"]
            gpus = [g for w in hw["workers"] for g in w.get("hardware", {}).get("gpus", [])] or hw["api"].get("gpus", [])
            if gpus and max(g.get("memory_total_mb") or 0 for g in gpus) < caps.estimated_vram_mb:
                out["warning"] = (f"Model needs ~{caps.estimated_vram_mb} MB VRAM; largest GPU has "
                                  f"{max(g.get('memory_total_mb') or 0 for g in gpus)} MB. Reduce batch/image size.")
        return out

    # ---- lifecycle ----------------------------------------------------------------------
    def submit(self, req: TrainingRequest, retry_of: str | None = None) -> Job:
        result = self.validate(req)
        if not result.valid:
            raise ValidationFailed("Training request is not valid",
                                   details=[i.model_dump() for i in result.issues if i.severity == "error"])
        job = self.jobs.add(Job(
            project_id=req.project_id, kind="train", status="queued", family=req.family,
            architecture=req.architecture, name=req.name or req.architecture,
            dataset_version_id=req.dataset_version_id, retry_of=retry_of,
            config={"params": result.params, "hardware": req.hardware.model_dump(),
                    "export_formats": req.export_formats, "name": req.name or req.architecture},
            progress={"message": "Queued"}))
        job.run_prefix = StorageKeys.run(req.project_id, job.id)
        self._enqueue(job)
        return job

    def _enqueue(self, job: Job) -> None:
        self.s.commit()  # the worker must see the row before it picks the task up
        task_id = self.c.queue.submit(job.id)
        job = self.jobs.require(job.id)
        if task_id and job.status == "queued":
            job.queue_task_id = task_id
        self.s.commit()
        self.c.events.publish("job.status", job_out(job).model_dump(mode="json"))

    def get(self, job_id: str) -> Job:
        return self.jobs.require(job_id)

    def list(self, **filters) -> list[Job]:
        return list(self.jobs.list(**filters))

    def cancel(self, job_id: str, force: bool = False) -> Job:
        job = self.jobs.require(job_id)
        if job.status in FINISHED:
            raise ConflictError(f"Job is already {job.status}")
        if job.status in ("queued", "pending") or force:
            job.status, job.finished_at = "cancelled", utcnow()
            job.cancel_requested = True
            job.progress = {**(job.progress or {}), "message": "Cancelled" + (" (forced)" if force else "")}
            self.c.queue.revoke(job.queue_task_id, terminate=force)
        else:
            job.cancel_requested = True
            job.progress = {**(job.progress or {}), "message": "Cancellation requested"}
        self.s.commit()
        self.c.events.publish("job.status", job_out(job).model_dump(mode="json"))
        return job

    def retry(self, job_id: str) -> Job:
        job = self.jobs.require(job_id)
        if job.status not in ("failed", "cancelled"):
            raise ConflictError("Only failed or cancelled jobs can be retried")
        if job.kind != "train":
            raise ConflictError("Retry exports from the model page")
        cfg = job.config or {}
        req = TrainingRequest(project_id=job.project_id, dataset_version_id=job.dataset_version_id or "",
                              family=job.family, architecture=job.architecture, name=cfg.get("name"),
                              params=cfg.get("params", {}), hardware=cfg.get("hardware", {"device": "auto"}),
                              export_formats=cfg.get("export_formats", []))
        return self.submit(req, retry_of=job.id)

    def delete(self, job_id: str) -> None:
        job = self.jobs.require(job_id)
        if job.status not in FINISHED:
            raise ConflictError("Cancel the job before deleting it")
        if job.run_prefix:
            self.c.storage.delete_prefix(job.run_prefix)
        self.jobs.delete(job)

    # ---- observability ------------------------------------------------------------------
    def logs(self, job_id: str, offset: int = 0, limit: int = 2000) -> tuple[list[str], int]:
        job = self.jobs.require(job_id)
        key = f"{job.run_prefix}/logs/train.log"
        if not job.run_prefix or not self.c.storage.exists(key):
            return [], offset
        lines = self.c.storage.get_text(key).splitlines()
        chunk = lines[offset: offset + limit]
        return chunk, offset + len(chunk)

    def metrics(self, job_id: str) -> list[MetricPoint]:
        self.jobs.require(job_id)
        return [MetricPoint(epoch=m.epoch, step=m.step, phase=m.phase, values=m.values, timestamp=m.created_at)
                for m in self.jobs.metrics(job_id)]

    def checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        self.jobs.require(job_id)
        return [{"name": c.name, "size_bytes": c.size_bytes, "epoch": c.epoch, "metadata": c.meta or {},
                 "created_at": c.created_at} for c in self.jobs.checkpoints(job_id)]

    def require_job(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise NotFoundError(f"Job '{job_id}' not found")
        return job
