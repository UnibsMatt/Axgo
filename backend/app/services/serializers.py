"""ORM → API schema conversion (URLs, derived fields)."""
from __future__ import annotations

from datetime import timezone

from app.models import Annotation, DatasetItem, Job, ModelExport, ModelVersion
from app.schemas import AnnotationOut, DatasetItemOut, ExportOut, JobOut, ModelOut

API = "/api/v1"


def _aware(dt):
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt


def annotation_out(a: Annotation) -> AnnotationOut:
    return AnnotationOut(
        id=a.id, item_id=a.item_id, dataset_id=a.dataset_id, status=a.status, labels=list(a.labels or []),
        anomaly_label=a.anomaly_label, defect_category=a.defect_category, has_mask=bool(a.mask_key),
        mask_url=f"{API}/annotations/{a.item_id}/mask?rev={a.mask_revision}" if a.mask_key else None,
        mask_revision=a.mask_revision, updated_at=_aware(a.updated_at))


def item_out(item: DatasetItem) -> DatasetItemOut:
    base = f"{API}/datasets/{item.dataset_id}/images/{item.id}"
    return DatasetItemOut(
        id=item.id, dataset_id=item.dataset_id, original_name=item.original_name, width=item.width,
        height=item.height, size_bytes=item.size_bytes, split=item.split, created_at=_aware(item.created_at),
        image_url=f"{base}/file", thumbnail_url=f"{base}/thumbnail",
        annotation=annotation_out(item.annotation) if item.annotation else None)


def job_out(job: Job) -> JobOut:
    started, finished = _aware(job.started_at), _aware(job.finished_at)
    duration = None
    if started:
        from app.models import utcnow

        duration = ((finished or utcnow()) - started).total_seconds()
    return JobOut(
        id=job.id, project_id=job.project_id, kind=job.kind, status=job.status, family=job.family,
        architecture=job.architecture, name=job.name, dataset_version_id=job.dataset_version_id,
        config=job.config or {}, device=job.device, worker=job.worker, progress=job.progress or {},
        latest_metrics=job.latest_metrics or {}, error=job.error, cancel_requested=job.cancel_requested,
        retry_of=job.retry_of, model_id=job.model_id, export_id=job.export_id, created_at=_aware(job.created_at),
        started_at=started, finished_at=finished, duration_s=duration, resources=job.resources or {})


def export_out(e: ModelExport) -> ExportOut:
    return ExportOut(
        id=e.id, model_id=e.model_id, format=e.format, status=e.status, job_id=e.job_id, manifest=e.manifest,
        validation=e.validation, error=e.error, created_at=_aware(e.created_at),
        download_url=f"{API}/exports/{e.id}/download" if e.status == "completed" and e.bundle_key else None,
        files=list(e.files or []))


def model_out(m: ModelVersion, supported_formats: list[str]) -> ModelOut:
    return ModelOut(
        id=m.id, project_id=m.project_id, job_id=m.job_id, name=m.name, family=m.family,
        architecture=m.architecture, framework=m.framework, version=m.version,
        dataset_version_id=m.dataset_version_id, config=m.config or {}, metrics=m.metrics or {},
        evaluation=m.evaluation, history=m.history or [], status=m.status, model_meta=m.model_meta or {},
        created_at=_aware(m.created_at), artifact_prefix=m.artifact_prefix,
        supported_export_formats=supported_formats, exports=[export_out(e) for e in m.exports])
