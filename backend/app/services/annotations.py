"""Annotation persistence: labels, anomaly status, defect categories, masks (revisioned)."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.container import Container
from app.core.exceptions import NotFoundError, ValidationFailed
from app.models import Annotation, DatasetItem, Project
from app.repositories import AnnotationRepo, ClassRepo, DatasetRepo, ItemRepo, ProjectRepo
from app.schemas import AnnotationBulk, AnnotationUpsert
from app.services.datasets import normalize_mask
from app.storage import StorageKeys


class AnnotationService:
    def __init__(self, session: Session, container: Container) -> None:
        self.s, self.c = session, container
        self.annotations, self.items = AnnotationRepo(session), ItemRepo(session)
        self.datasets, self.projects, self.classes = DatasetRepo(session), ProjectRepo(session), ClassRepo(session)

    def _context(self, item_id: str) -> tuple[DatasetItem, Project]:
        item = self.items.require(item_id)
        dataset = self.datasets.require(item.dataset_id)
        return item, self.projects.require(dataset.project_id)

    def _get_or_create(self, item: DatasetItem) -> Annotation:
        ann = self.annotations.for_item(item.id)
        if ann is None:
            ann = self.annotations.add(Annotation(item_id=item.id, dataset_id=item.dataset_id, labels=[],
                                                  status="unannotated"))
        return ann

    def _check_classes(self, project: Project, class_ids: list[str]) -> None:
        valid = {c.id for c in self.classes.for_project(project.id)}
        unknown = [c for c in class_ids if c not in valid]
        if unknown:
            raise ValidationFailed(f"Unknown class id(s): {unknown}")

    @staticmethod
    def _derive_status(project: Project, ann: Annotation) -> str:
        if project.task_type == "classification":
            return "annotated" if ann.labels else "unannotated"
        if project.task_type == "anomaly":
            return "annotated" if ann.anomaly_label else "unannotated"
        return "annotated" if ann.mask_key else "unannotated"

    def list(self, dataset_id: str, item_ids: list[str] | None = None) -> list[Annotation]:
        self.datasets.require(dataset_id)
        return list(self.annotations.for_dataset(dataset_id, item_ids))

    def upsert(self, data: AnnotationUpsert) -> Annotation:
        item, project = self._context(data.item_id)
        ann = self._get_or_create(item)
        if data.labels is not None:
            self._check_classes(project, data.labels)
            labels = list(dict.fromkeys(data.labels))
            if not project.multi_label and len(labels) > 1:
                labels = labels[-1:]  # single-label: last selection wins
            ann.labels = labels
        if data.anomaly_label is not None:
            if project.task_type != "anomaly":
                raise ValidationFailed("anomaly_label is only valid for anomaly projects")
            ann.anomaly_label = data.anomaly_label
        if data.clear_anomaly_label:
            ann.anomaly_label = None
        if data.defect_category is not None:
            if data.defect_category:
                self._check_classes(project, [data.defect_category])
            ann.defect_category = data.defect_category or None
        ann.status = data.status or self._derive_status(project, ann)
        if ann.status == "unannotated" and project.task_type == "anomaly" and data.status == "unannotated":
            ann.anomaly_label = None
        self.s.flush()
        return ann

    def bulk(self, data: AnnotationBulk) -> int:
        if not data.item_ids:
            return 0
        first, project = self._context(data.item_ids[0])
        items = self.items.in_dataset(first.dataset_id, data.item_ids)
        if len(items) != len(set(data.item_ids)):
            raise NotFoundError("Some items do not exist in this dataset")
        if data.labels is not None:
            self._check_classes(project, data.labels)
        for item in items:
            ann = self._get_or_create(item)
            if data.labels is not None:
                current = list(ann.labels or [])
                if data.mode == "set":
                    current = list(data.labels)
                elif data.mode == "add":
                    current = current + [x for x in data.labels if x not in current]
                else:
                    current = [x for x in current if x not in data.labels]
                if not project.multi_label and len(current) > 1:
                    current = current[-1:]
                ann.labels = current
            if data.anomaly_label is not None:
                ann.anomaly_label = data.anomaly_label
            ann.status = data.status or self._derive_status(project, ann)
            if data.status == "unannotated":
                ann.labels, ann.anomaly_label = [], None
        self.s.flush()
        return len(items)

    def reset(self, item_id: str) -> None:
        ann = self.annotations.for_item(item_id)
        if ann:
            if ann.mask_key:
                self.c.storage.delete(ann.mask_key)
            self.annotations.delete(ann)

    # ---- masks --------------------------------------------------------------------------
    def save_mask(self, item_id: str, data: bytes) -> Annotation:
        item, project = self._context(item_id)
        if project.task_type not in ("anomaly", "segmentation"):
            raise ValidationFailed("Masks are only supported for anomaly and segmentation projects")
        png = normalize_mask(data, item.width, item.height, project.task_type, self.c.settings.max_image_pixels)
        ann = self._get_or_create(item)
        old = ann.mask_key
        ann.mask_revision = (ann.mask_revision or 0) + 1
        ann.mask_key = self.c.storage.put_bytes(
            StorageKeys.mask(project.id, item.dataset_id, item.id, ann.mask_revision), png)
        if project.task_type == "anomaly" and not ann.anomaly_label:
            ann.anomaly_label = "anomalous"
        if ann.status != "partial":
            ann.status = self._derive_status(project, ann)
        self.s.flush()
        if old:
            # keep the old revision if a dataset version references it (snapshots are immutable)
            self._maybe_delete_mask(old)
        return ann

    def _maybe_delete_mask(self, key: str) -> None:
        from sqlalchemy import select

        from app.models import DatasetVersion

        versions = self.s.scalars(select(DatasetVersion.manifest_key)).all()
        for vkey in versions:
            try:
                if key in self.c.storage.get_text(vkey):
                    return
            except Exception:
                continue
        self.c.storage.delete(key)

    def delete_mask(self, item_id: str) -> Annotation:
        item, project = self._context(item_id)
        ann = self.annotations.for_item(item_id)
        if ann is None or not ann.mask_key:
            raise NotFoundError("No mask for this item")
        old, ann.mask_key = ann.mask_key, None
        if ann.status != "partial":
            ann.status = self._derive_status(project, ann)
        self.s.flush()
        self._maybe_delete_mask(old)
        return ann

    def mask_key(self, item_id: str) -> str:
        ann = self.annotations.for_item(item_id)
        if ann is None or not ann.mask_key:
            raise NotFoundError("No mask for this item")
        return ann.mask_key
