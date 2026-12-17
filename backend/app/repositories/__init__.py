"""Thin data-access helpers. Services own business rules; repositories own queries."""
from __future__ import annotations

from typing import Generic, Iterable, Sequence, TypeVar

from sqlalchemy import String, cast, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import NotFoundError
from app.models import (
    Annotation,
    Dataset,
    DatasetItem,
    DatasetVersion,
    Job,
    JobCheckpoint,
    JobMetric,
    LabelClass,
    ModelExport,
    ModelVersion,
    Project,
)

M = TypeVar("M")


class Repository(Generic[M]):
    model: type[M]
    label = "Resource"

    def __init__(self, session: Session) -> None:
        self.s = session

    def get(self, id_: str) -> M | None:
        return self.s.get(self.model, id_)

    def require(self, id_: str) -> M:
        obj = self.get(id_)
        if obj is None:
            raise NotFoundError(f"{self.label} '{id_}' not found")
        return obj

    def add(self, obj: M) -> M:
        self.s.add(obj)
        self.s.flush()
        return obj

    def delete(self, obj: M) -> None:
        self.s.delete(obj)
        self.s.flush()

    def count(self, *where) -> int:
        return int(self.s.scalar(select(func.count()).select_from(self.model).where(*where)) or 0)


class ProjectRepo(Repository[Project]):
    model, label = Project, "Project"

    def list(self) -> Sequence[Project]:
        return self.s.scalars(select(Project).order_by(Project.created_at.desc())).all()


class ClassRepo(Repository[LabelClass]):
    model, label = LabelClass, "Class"

    def for_project(self, project_id: str) -> Sequence[LabelClass]:
        return self.s.scalars(select(LabelClass).where(LabelClass.project_id == project_id)
                              .order_by(LabelClass.index)).all()

    def by_name(self, project_id: str, name: str) -> LabelClass | None:
        return self.s.scalar(select(LabelClass).where(LabelClass.project_id == project_id, LabelClass.name == name))


class DatasetRepo(Repository[Dataset]):
    model, label = Dataset, "Dataset"

    def list(self, project_id: str | None = None) -> Sequence[Dataset]:
        q = select(Dataset).order_by(Dataset.created_at.desc())
        if project_id:
            q = q.where(Dataset.project_id == project_id)
        return self.s.scalars(q).all()


class ItemRepo(Repository[DatasetItem]):
    model, label = DatasetItem, "Image"

    def by_checksum(self, dataset_id: str, checksum: str) -> DatasetItem | None:
        return self.s.scalar(select(DatasetItem).where(DatasetItem.dataset_id == dataset_id,
                                                       DatasetItem.checksum == checksum))

    def in_dataset(self, dataset_id: str, ids: Iterable[str]) -> Sequence[DatasetItem]:
        return self.s.scalars(select(DatasetItem).where(DatasetItem.dataset_id == dataset_id,
                                                        DatasetItem.id.in_(list(ids)))
                              .options(selectinload(DatasetItem.annotation))).all()

    def all_with_annotations(self, dataset_id: str) -> Sequence[DatasetItem]:
        return self.s.scalars(select(DatasetItem).where(DatasetItem.dataset_id == dataset_id)
                              .options(selectinload(DatasetItem.annotation))
                              .order_by(DatasetItem.created_at, DatasetItem.id)).all()

    def search(self, dataset_id: str, *, offset: int, limit: int, split: str | None = None,
               class_id: str | None = None, status: str | None = None, anomaly_label: str | None = None,
               search: str | None = None) -> tuple[Sequence[DatasetItem], int]:
        q = select(DatasetItem).outerjoin(Annotation, Annotation.item_id == DatasetItem.id).where(
            DatasetItem.dataset_id == dataset_id)
        if split:
            q = q.where(DatasetItem.split == split)
        if class_id:
            q = q.where(or_(cast(Annotation.labels, String).like(f'%"{class_id}"%'),
                            Annotation.defect_category == class_id))
        if status == "unannotated":
            q = q.where(or_(Annotation.id.is_(None), Annotation.status == "unannotated"))
        elif status in ("annotated", "partial"):
            q = q.where(Annotation.status == status)
        if anomaly_label == "none":
            q = q.where(or_(Annotation.id.is_(None), Annotation.anomaly_label.is_(None)))
        elif anomaly_label:
            q = q.where(Annotation.anomaly_label == anomaly_label)
        if search:
            q = q.where(DatasetItem.original_name.ilike(f"%{search}%"))
        total = int(self.s.scalar(select(func.count()).select_from(q.subquery())) or 0)
        rows = self.s.scalars(q.options(selectinload(DatasetItem.annotation))
                              .order_by(DatasetItem.created_at, DatasetItem.id).offset(offset).limit(limit)).all()
        return rows, total


class AnnotationRepo(Repository[Annotation]):
    model, label = Annotation, "Annotation"

    def for_item(self, item_id: str) -> Annotation | None:
        return self.s.scalar(select(Annotation).where(Annotation.item_id == item_id))

    def for_dataset(self, dataset_id: str, item_ids: list[str] | None = None) -> Sequence[Annotation]:
        q = select(Annotation).where(Annotation.dataset_id == dataset_id)
        if item_ids:
            q = q.where(Annotation.item_id.in_(item_ids))
        return self.s.scalars(q).all()


class VersionRepo(Repository[DatasetVersion]):
    model, label = DatasetVersion, "Dataset version"

    def for_dataset(self, dataset_id: str) -> Sequence[DatasetVersion]:
        return self.s.scalars(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id)
                              .order_by(DatasetVersion.version.desc())).all()

    def next_version(self, dataset_id: str) -> int:
        return int(self.s.scalar(select(func.max(DatasetVersion.version))
                                 .where(DatasetVersion.dataset_id == dataset_id)) or 0) + 1


class JobRepo(Repository[Job]):
    model, label = Job, "Job"

    def list(self, *, project_id: str | None = None, status: str | None = None, kind: str | None = None,
             limit: int = 100) -> Sequence[Job]:
        q = select(Job).order_by(Job.created_at.desc()).limit(limit)
        if project_id:
            q = q.where(Job.project_id == project_id)
        if status:
            q = q.where(Job.status.in_(status.split(",")))
        if kind:
            q = q.where(Job.kind == kind)
        return self.s.scalars(q).all()

    def status_counts(self) -> dict[str, int]:
        rows = self.s.execute(select(Job.status, func.count()).group_by(Job.status)).all()
        return {status: int(n) for status, n in rows}

    def metrics(self, job_id: str) -> Sequence[JobMetric]:
        return self.s.scalars(select(JobMetric).where(JobMetric.job_id == job_id).order_by(JobMetric.id)).all()

    def checkpoints(self, job_id: str) -> Sequence[JobCheckpoint]:
        return self.s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == job_id)
                              .order_by(JobCheckpoint.id)).all()


class ModelRepo(Repository[ModelVersion]):
    model, label = ModelVersion, "Model"

    def list(self, *, project_id: str | None = None, family: str | None = None,
             status: str | None = None) -> Sequence[ModelVersion]:
        q = select(ModelVersion).options(selectinload(ModelVersion.exports)).order_by(ModelVersion.created_at.desc())
        if project_id:
            q = q.where(ModelVersion.project_id == project_id)
        if family:
            q = q.where(ModelVersion.family == family)
        if status:
            q = q.where(ModelVersion.status == status)
        return self.s.scalars(q).all()

    def next_version(self, project_id: str, name: str) -> int:
        return int(self.s.scalar(select(func.max(ModelVersion.version)).where(
            ModelVersion.project_id == project_id, ModelVersion.name == name)) or 0) + 1


class ExportRepo(Repository[ModelExport]):
    model, label = ModelExport, "Export"
