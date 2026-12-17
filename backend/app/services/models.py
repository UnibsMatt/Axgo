"""Model registry (trained versions) and export requests."""
from __future__ import annotations

from pathlib import PurePosixPath
from sqlalchemy.orm import Session

from app.core.container import Container
from app.core.exceptions import ConflictError, NotFoundError, UnsupportedOperation
from app.models import Job, ModelExport, ModelVersion
from app.repositories import ExportRepo, JobRepo, ModelRepo
from app.schemas import ArtifactOut, CompareOut, ExportCreate, ModelOut, ModelUpdate
from app.services.serializers import export_out, job_out, model_out
from app.storage import StorageKeys


class ModelService:
    def __init__(self, session: Session, container: Container) -> None:
        self.s, self.c = session, container
        self.models, self.exports, self.jobs = ModelRepo(session), ExportRepo(session), JobRepo(session)

    def supported_formats(self, m: ModelVersion) -> list[str]:
        try:
            return self.c.registry.get(m.family, m.architecture)().supported_export_formats()
        except NotFoundError:
            return []

    def out(self, m: ModelVersion) -> ModelOut:
        return model_out(m, self.supported_formats(m))

    def list(self, **filters) -> list[ModelOut]:
        return [self.out(m) for m in self.models.list(**filters)]

    def get(self, model_id: str) -> ModelVersion:
        return self.models.require(model_id)

    def update(self, model_id: str, data: ModelUpdate) -> ModelVersion:
        m = self.models.require(model_id)
        if data.name:
            m.name = data.name
        if data.status == "production":
            return self.promote(model_id)
        if data.status:
            m.status = data.status
        self.s.flush()
        return m

    def promote(self, model_id: str) -> ModelVersion:
        m = self.models.require(model_id)
        for other in self.models.list(project_id=m.project_id):
            if other.id != m.id and other.name == m.name and other.status == "production":
                other.status = "staged"
        m.status = "production"
        self.s.flush()
        return m

    def delete(self, model_id: str) -> None:
        m = self.models.require(model_id)
        busy = [e for e in m.exports if e.status in ("pending", "running")]
        if busy:
            raise ConflictError("Model has exports in progress")
        self.c.storage.delete_prefix(m.artifact_prefix)
        self.models.delete(m)

    def compare(self, ids: list[str]) -> CompareOut:
        models = [self.models.require(i) for i in ids]
        keys: list[str] = []
        for m in models:
            for source in (m.metrics or {}, (m.evaluation or {}).get("metrics", {})):
                for k, v in source.items():
                    if isinstance(v, (int, float)) and k not in keys:
                        keys.append(k)
        return CompareOut(models=[self.out(m) for m in models], metric_keys=keys)

    # ---- exports ------------------------------------------------------------------------
    def request_export(self, model_id: str, data: ExportCreate) -> ModelExport:
        m = self.models.require(model_id)
        formats = self.supported_formats(m)
        if data.format not in formats:
            raise UnsupportedOperation(f"{m.family}/{m.architecture} supports {formats}, not '{data.format}'")
        if any(e.format == data.format and e.status in ("pending", "running") for e in m.exports):
            raise ConflictError(f"A {data.format} export is already in progress")
        export = self.exports.add(ModelExport(model_id=m.id, format=data.format, status="pending",
                                              options=data.options))
        job = self.jobs.add(Job(project_id=m.project_id, kind="export", status="queued", family=m.family,
                                architecture=m.architecture, name=f"{m.name} v{m.version} → {data.format}",
                                dataset_version_id=None, model_id=m.id, export_id=export.id,
                                config={"format": data.format, "options": data.options,
                                        "hardware": {"device": "cpu"}},
                                progress={"message": "Queued"}))
        export.job_id = job.id
        self.s.commit()
        task_id = self.c.queue.submit(job.id)
        job = self.jobs.require(job.id)
        if task_id and job.status == "queued":
            job.queue_task_id = task_id
        self.s.commit()
        self.c.events.publish("job.status", job_out(job).model_dump(mode="json"))
        self.c.events.publish("export.status", export_out(export).model_dump(mode="json"))
        return self.exports.require(export.id)

    def list_exports(self, model_id: str) -> list[ModelExport]:
        return list(self.models.require(model_id).exports)

    def get_export(self, export_id: str) -> ModelExport:
        return self.exports.require(export_id)

    def export_bundle_key(self, export_id: str) -> str:
        e = self.exports.require(export_id)
        if e.status != "completed" or not e.bundle_key:
            raise NotFoundError("Export is not completed")
        return e.bundle_key

    # ---- artifacts ----------------------------------------------------------------------
    def artifacts(self, model_id: str) -> list[ArtifactOut]:
        m = self.models.require(model_id)
        out = []
        for key in self.c.storage.list(m.artifact_prefix):
            out.append(ArtifactOut(key=key, name=key[len(m.artifact_prefix) + 1:], size_bytes=self.c.storage.size(key),
                                   download_url=f"/api/v1/models/{m.id}/artifacts/download?key={key}"))
        return out

    def artifact_key(self, model_id: str, key: str) -> str:
        m = self.models.require(model_id)
        norm = str(PurePosixPath(key))
        if not norm.startswith(m.artifact_prefix + "/") or ".." in PurePosixPath(norm).parts:
            raise NotFoundError("Artifact does not belong to this model")
        if not self.c.storage.exists(norm):
            raise NotFoundError("Artifact not found")
        return norm


def model_prefix(project_id: str, family: str, architecture: str, version: int) -> str:
    return StorageKeys.model(project_id, family, architecture, version)

