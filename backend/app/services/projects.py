"""Project and class (label) management."""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.container import Container
from app.core.exceptions import ConflictError, ValidationFailed
from app.models import Annotation, Dataset, DatasetItem, Job, LabelClass, ModelVersion, Project
from app.repositories import ClassRepo, ProjectRepo
from app.schemas import ClassCreate, ClassUpdate, ProjectCreate, ProjectOut, ProjectUpdate
from app.storage import StorageKeys

PALETTE = ["#22c55e", "#ef4444", "#3b82f6", "#f59e0b", "#a855f7", "#06b6d4", "#ec4899", "#84cc16", "#f97316",
           "#14b8a6", "#6366f1", "#eab308"]


class ProjectService:
    def __init__(self, session: Session, container: Container) -> None:
        self.s, self.c = session, container
        self.projects, self.classes = ProjectRepo(session), ClassRepo(session)

    def _stats(self, project_id: str) -> dict[str, int]:
        s = self.s
        datasets = s.scalar(select(func.count()).select_from(Dataset).where(Dataset.project_id == project_id)) or 0
        images = s.scalar(select(func.count()).select_from(DatasetItem).join(Dataset)
                          .where(Dataset.project_id == project_id)) or 0
        annotated = s.scalar(select(func.count()).select_from(Annotation).join(Dataset, Annotation.dataset_id == Dataset.id)
                             .where(Dataset.project_id == project_id, Annotation.status == "annotated")) or 0
        return {
            "datasets": int(datasets), "images": int(images), "annotated": int(annotated),
            "classes": self.classes.count(LabelClass.project_id == project_id),
            "jobs": int(s.scalar(select(func.count()).select_from(Job).where(Job.project_id == project_id)) or 0),
            "models": int(s.scalar(select(func.count()).select_from(ModelVersion)
                                   .where(ModelVersion.project_id == project_id)) or 0),
        }

    def to_out(self, p: Project) -> ProjectOut:
        return ProjectOut(id=p.id, name=p.name, description=p.description, task_type=p.task_type,
                          multi_label=p.multi_label, metadata=p.meta or {}, created_at=p.created_at,
                          updated_at=p.updated_at, stats=self._stats(p.id))

    def list(self) -> list[ProjectOut]:
        return [self.to_out(p) for p in self.projects.list()]

    def get(self, project_id: str) -> ProjectOut:
        return self.to_out(self.projects.require(project_id))

    def create(self, data: ProjectCreate) -> ProjectOut:
        if data.multi_label and data.task_type != "classification":
            raise ValidationFailed("multi_label is only valid for classification projects")
        p = self.projects.add(Project(name=data.name, description=data.description, task_type=data.task_type,
                                      multi_label=data.multi_label, meta=data.metadata))
        if data.task_type == "segmentation":  # index 0 is reserved for background
            self.classes.add(LabelClass(project_id=p.id, name="background", color="#000000", index=0))
        return self.to_out(p)

    def update(self, project_id: str, data: ProjectUpdate) -> ProjectOut:
        p = self.projects.require(project_id)
        if data.name is not None:
            p.name = data.name
        if data.description is not None:
            p.description = data.description
        if data.metadata is not None:
            p.meta = data.metadata
        if data.multi_label is not None:
            if data.multi_label and p.task_type != "classification":
                raise ValidationFailed("multi_label is only valid for classification projects")
            p.multi_label = data.multi_label
        self.s.flush()
        return self.to_out(p)

    def delete(self, project_id: str) -> None:
        p = self.projects.require(project_id)
        active = self.s.scalar(select(func.count()).select_from(Job).where(
            Job.project_id == project_id, Job.status.in_(["queued", "pending", "running"])))
        if active:
            raise ConflictError("Project has active jobs; cancel them first")
        self.projects.delete(p)
        self.c.storage.delete_prefix(StorageKeys.project(project_id))

    # ---- classes ------------------------------------------------------------------------
    def list_classes(self, project_id: str) -> list[LabelClass]:
        self.projects.require(project_id)
        return list(self.classes.for_project(project_id))

    def create_class(self, project_id: str, data: ClassCreate) -> LabelClass:
        self.projects.require(project_id)
        if self.classes.by_name(project_id, data.name):
            raise ConflictError(f"Class '{data.name}' already exists")
        existing = self.classes.for_project(project_id)
        index = max((c.index for c in existing), default=-1) + 1
        color = data.color or PALETTE[index % len(PALETTE)]
        return self.classes.add(LabelClass(project_id=project_id, name=data.name, color=color, index=index,
                                           description=data.description))

    def ensure_class(self, project_id: str, name: str) -> tuple[LabelClass, bool]:
        existing = self.classes.by_name(project_id, name)
        if existing:
            return existing, False
        return self.create_class(project_id, ClassCreate(name=name)), True

    def update_class(self, class_id: str, data: ClassUpdate) -> LabelClass:
        c = self.classes.require(class_id)
        if data.name and data.name != c.name:
            if self.classes.by_name(c.project_id, data.name):
                raise ConflictError(f"Class '{data.name}' already exists")
            c.name = data.name
        if data.color:
            c.color = data.color
        if data.description is not None:
            c.description = data.description
        self.s.flush()
        return c

    def delete_class(self, class_id: str) -> None:
        c = self.classes.require(class_id)
        # Remove the label from every annotation in the project, then the class.
        rows = self.s.scalars(select(Annotation).join(Dataset, Annotation.dataset_id == Dataset.id)
                              .where(Dataset.project_id == c.project_id)).all()
        for a in rows:
            changed = False
            if c.id in (a.labels or []):
                a.labels = [x for x in a.labels if x != c.id]
                changed = True
            if a.defect_category == c.id:
                a.defect_category = None
            if changed and not a.labels and a.anomaly_label is None and not a.mask_key:
                a.status = "unannotated"
        self.classes.delete(c)
