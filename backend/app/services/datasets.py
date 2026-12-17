"""Dataset management: uploads/imports, listing, statistics, splits, versions (snapshots), export."""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image
from sqlalchemy.orm import Session

from app.core.container import Container
from app.core.exceptions import PayloadTooLarge, SecurityViolation, ValidationFailed
from app.core.security import iter_zip_members, safe_relative_path, sanitize_filename, validate_image_bytes
from app.ml.datasets.snapshot import compute_stats
from app.models import Annotation, Dataset, DatasetItem, DatasetVersion, Project, utcnow
from app.repositories import ClassRepo, DatasetRepo, ItemRepo, ProjectRepo, VersionRepo
from app.schemas import DatasetCreate, DatasetOut, DatasetUpdate, DatasetVersionOut, SplitRequest, UploadReport
from app.services.dataset_formats import IMPORT_FORMATS, plan_import
from app.services.projects import ProjectService
from app.storage import StorageKeys

THUMB_SIZE = 256
EXPORT_FORMATS = ("imagefolder", "anomalib_folder", "segmentation_pairs", "manifest")


def _checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _thumbnail(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        img.thumbnail((THUMB_SIZE, THUMB_SIZE))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def normalize_mask(data: bytes, width: int, height: int, task: str, max_pixels: int) -> bytes:
    """Validate a mask and store it as single-channel PNG at the image resolution."""
    validate_image_bytes(data, max_pixels)
    with Image.open(io.BytesIO(data)) as m:
        if m.mode in ("RGBA", "LA") and task == "anomaly":
            import numpy as np

            alpha = np.array(m.getchannel("A"))
            gray = np.array(m.convert("L"))
            m = Image.fromarray(((gray > 127) & (alpha > 0)).astype("uint8") * 255)
        else:
            m = m.convert("L")
        if m.size != (width, height):
            raise ValidationFailed(f"Mask size {m.size} does not match image size {(width, height)}")
        if task == "anomaly":
            m = m.point(lambda v: 255 if v > 127 else 0)
        buf = io.BytesIO()
        m.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


class DatasetService:
    def __init__(self, session: Session, container: Container) -> None:
        self.s, self.c = session, container
        self.datasets, self.items, self.versions = DatasetRepo(session), ItemRepo(session), VersionRepo(session)
        self.projects, self.classes = ProjectRepo(session), ClassRepo(session)

    # ---- CRUD ---------------------------------------------------------------------------
    def to_out(self, d: Dataset) -> DatasetOut:
        versions = self.versions.for_dataset(d.id)
        stats = self.stats(d.id)
        return DatasetOut(id=d.id, project_id=d.project_id, name=d.name, description=d.description,
                          created_at=d.created_at, item_count=stats["total"], stats=stats,
                          latest_version=DatasetVersionOut.model_validate(versions[0]) if versions else None)

    def list(self, project_id: str | None) -> list[DatasetOut]:
        return [self.to_out(d) for d in self.datasets.list(project_id)]

    def create(self, data: DatasetCreate) -> DatasetOut:
        self.projects.require(data.project_id)
        return self.to_out(self.datasets.add(Dataset(project_id=data.project_id, name=data.name,
                                                     description=data.description)))

    def update(self, dataset_id: str, data: DatasetUpdate) -> DatasetOut:
        d = self.datasets.require(dataset_id)
        if data.name is not None:
            d.name = data.name
        if data.description is not None:
            d.description = data.description
        self.s.flush()
        return self.to_out(d)

    def delete(self, dataset_id: str) -> None:
        d = self.datasets.require(dataset_id)
        self.datasets.delete(d)
        self.c.storage.delete_prefix(StorageKeys.dataset(d.project_id, d.id))
        self.c.storage.delete_prefix(f"projects/{d.project_id}/annotations/{d.id}")

    def project_of(self, dataset_id: str) -> tuple[Dataset, Project]:
        d = self.datasets.require(dataset_id)
        return d, self.projects.require(d.project_id)

    # ---- upload / import ----------------------------------------------------------------
    def upload(self, dataset_id: str, files: list[tuple[str, bytes]], import_format: str = "auto",
               split: str | None = None) -> UploadReport:
        if import_format not in IMPORT_FORMATS:
            raise ValidationFailed(f"Unknown import_format '{import_format}'. Use one of {IMPORT_FORMATS}")
        d, project = self.project_of(dataset_id)
        st = self.c.settings
        collected: list[tuple[PurePosixPath, bytes]] = []
        report = UploadReport()
        for name, data in files:
            if name.lower().endswith(".zip"):
                for member in iter_zip_members(data, max_files=st.max_zip_files,
                                               max_total_bytes=st.max_zip_uncompressed_mb * 2**20):
                    collected.append((member.path, member.data))
            else:
                try:
                    collected.append((safe_relative_path(name), data))
                except SecurityViolation:
                    collected.append((PurePosixPath(sanitize_filename(name)), data))
        plan = plan_import(project.task_type, collected, import_format)
        report.skipped.extend(plan.skipped)
        projects = ProjectService(self.s, self.c)
        for entry in plan.entries:
            try:
                width, height, _ = validate_image_bytes(entry.data, st.max_image_pixels)
            except (SecurityViolation, PayloadTooLarge) as exc:
                report.skipped.append({"name": str(entry.path), "reason": exc.message})
                continue
            checksum = _checksum(entry.data)
            if self.items.by_checksum(d.id, checksum):
                report.duplicates += 1
                continue
            ext = PurePosixPath(entry.path.name.lower()).suffix
            key = StorageKeys.image(d.project_id, d.id, checksum, ext)
            self.c.storage.put_bytes(key, entry.data)
            item = DatasetItem(dataset_id=d.id, storage_key=key, original_name=sanitize_filename(entry.path.name),
                               checksum=checksum, width=width, height=height, size_bytes=len(entry.data),
                               split=split or entry.split or "unassigned")
            self.items.add(item)
            thumb_key = StorageKeys.thumbnail(d.project_id, d.id, item.id)
            try:
                self.c.storage.put_bytes(thumb_key, _thumbnail(entry.data))
                item.thumbnail_key = thumb_key
            except Exception:
                pass
            report.added += 1
            imported = self._import_annotation(project, d, item, entry, projects, report)
            report.annotations_imported += int(imported)
        self.s.flush()
        return report

    def _import_annotation(self, project: Project, d: Dataset, item: DatasetItem, entry, projects: ProjectService,
                           report: UploadReport) -> bool:
        ann = Annotation(item_id=item.id, dataset_id=d.id, status="unannotated", labels=[])
        touched = False
        if project.task_type == "classification" and entry.labels:
            ids = []
            for name in entry.labels[: None if project.multi_label else 1]:
                cls, created = projects.ensure_class(project.id, name)
                if created:
                    report.labels_created.append(name)
                ids.append(cls.id)
            ann.labels, ann.status, touched = ids, "annotated", True
        if project.task_type == "anomaly" and entry.anomaly_label:
            ann.anomaly_label, ann.status, touched = entry.anomaly_label, "annotated", True
            if entry.defect_category:
                cls, created = projects.ensure_class(project.id, entry.defect_category)
                if created:
                    report.labels_created.append(entry.defect_category)
                ann.defect_category = cls.id
        if entry.mask is not None and project.task_type in ("anomaly", "segmentation"):
            try:
                png = normalize_mask(entry.mask, item.width, item.height, project.task_type,
                                     self.c.settings.max_image_pixels)
                ann.mask_revision = 1
                ann.mask_key = self.c.storage.put_bytes(StorageKeys.mask(project.id, d.id, item.id, 1), png)
                if project.task_type == "segmentation":
                    ann.status = "annotated"
                touched = True
            except Exception as exc:
                report.skipped.append({"name": f"mask for {entry.path}", "reason": str(getattr(exc, 'message', exc))})
        if touched:
            self.s.add(ann)
        return touched

    # ---- items --------------------------------------------------------------------------
    def delete_items(self, dataset_id: str, item_ids: list[str]) -> int:
        items = self.items.in_dataset(dataset_id, item_ids)
        for item in items:
            for key in (item.thumbnail_key, item.annotation.mask_key if item.annotation else None):
                if key:
                    self.c.storage.delete(key)
            # images are content-addressed per dataset; delete file only if no other item references it
            self.s.delete(item)
            self.s.flush()
            if not self.items.by_checksum(dataset_id, item.checksum):
                self.c.storage.delete(item.storage_key)
        return len(items)

    def set_split(self, dataset_id: str, item_ids: list[str], split: str) -> int:
        items = self.items.in_dataset(dataset_id, item_ids)
        for item in items:
            item.split = split
        self.s.flush()
        return len(items)

    # ---- stats / splits -----------------------------------------------------------------
    def _sample_dicts(self, dataset_id: str, project: Project) -> tuple[list[dict[str, Any]], dict[str, str], list]:
        classes = self.classes.for_project(project.id)
        names = {c.id: c.name for c in classes}
        samples = []
        for item in self.items.all_with_annotations(dataset_id):
            a = item.annotation
            partial = a is not None and a.status == "partial"
            samples.append({
                "id": item.id, "image": item.storage_key, "split": item.split, "width": item.width,
                "height": item.height,
                "labels": [names[x] for x in (a.labels or []) if x in names] if a and not partial else [],
                "anomaly_label": a.anomaly_label if a and not partial else None,
                "defect_category": names.get(a.defect_category) if a and a.defect_category else None,
                "mask": a.mask_key if a and a.mask_key and not partial else None,
                "_status": a.status if a else "unannotated",
            })
        return samples, names, list(classes)

    def stats(self, dataset_id: str) -> dict[str, Any]:
        d, project = self.project_of(dataset_id)
        samples, _, classes = self._sample_dicts(dataset_id, project)
        stats = compute_stats(project.task_type, samples, [c.name for c in classes])
        stats["partial"] = sum(1 for s in samples if s["_status"] == "partial")
        return stats

    def auto_split(self, dataset_id: str, req: SplitRequest) -> dict[str, Any]:
        total = req.train + req.val + req.test
        if total <= 0:
            raise ValidationFailed("Split ratios must sum to a positive number")
        ratios = {"train": req.train / total, "val": req.val / total, "test": req.test / total}
        d, project = self.project_of(dataset_id)
        items = self.items.all_with_annotations(dataset_id)
        if req.only_unassigned:
            items = [i for i in items if i.split == "unassigned"]
        rng = random.Random(req.seed)
        groups: dict[str, list[DatasetItem]] = defaultdict(list)
        for item in items:
            a = item.annotation
            if project.task_type == "anomaly":
                key = a.anomaly_label if a and a.anomaly_label else "_none"
            elif req.stratify and a and a.labels:
                key = a.labels[0]
            else:
                key = "_all"
            groups[key].append(item)
        for key, members in groups.items():
            members.sort(key=lambda i: i.id)
            rng.shuffle(members)
            if project.task_type == "anomaly" and key == "anomalous":
                # never train on anomalies: distribute over val/test proportionally
                vt = ratios["val"] + ratios["test"]
                local = {"train": 0.0, "val": ratios["val"] / vt if vt else 0.5, "test": ratios["test"] / vt if vt else 0.5}
            else:
                local = ratios
            n = len(members)
            n_train = int(round(n * local["train"]))
            n_val = int(round(n * local["val"]))
            for idx, item in enumerate(members):
                item.split = "train" if idx < n_train else ("val" if idx < n_train + n_val else "test")
        self.s.flush()
        return self.stats(dataset_id)

    # ---- versions -----------------------------------------------------------------------
    def create_version(self, dataset_id: str, note: str = "") -> DatasetVersion:
        d, project = self.project_of(dataset_id)
        samples, _, classes = self._sample_dicts(dataset_id, project)
        if not samples:
            raise ValidationFailed("Cannot version an empty dataset")
        version = self.versions.next_version(dataset_id)
        clean = [{k: v for k, v in s.items() if not k.startswith("_")} for s in samples]
        stats = compute_stats(project.task_type, clean, [c.name for c in classes])
        manifest = {
            "schema_version": "1.0", "dataset_id": d.id, "dataset_name": d.name, "project_id": project.id,
            "version": version, "task": project.task_type, "multi_label": project.multi_label,
            "created_at": utcnow().isoformat(),
            "classes": [{"name": c.name, "index": c.index, "color": c.color} for c in classes],
            "samples": clean, "stats": stats,
        }
        key = StorageKeys.dataset_version(project.id, d.id, version)
        self.c.storage.put_text(key, json.dumps(manifest, indent=1))
        return self.versions.add(DatasetVersion(dataset_id=d.id, version=version, note=note, manifest_key=key,
                                                item_count=len(clean), stats=stats))

    def load_version_manifest(self, version_id: str) -> dict[str, Any]:
        v = self.versions.require(version_id)
        return json.loads(self.c.storage.get_text(v.manifest_key))

    # ---- export -------------------------------------------------------------------------
    def export_zip(self, dataset_id: str, fmt: str, version_id: str | None = None) -> Path:
        if fmt not in EXPORT_FORMATS:
            raise ValidationFailed(f"Unknown export format '{fmt}'. Use one of {EXPORT_FORMATS}")
        d, project = self.project_of(dataset_id)
        if version_id:
            manifest = self.load_version_manifest(version_id)
            if manifest["dataset_id"] != d.id:
                raise ValidationFailed("Version does not belong to this dataset")
        else:
            samples, _, classes = self._sample_dicts(dataset_id, project)
            manifest = {"schema_version": "1.0", "dataset_id": d.id, "dataset_name": d.name, "version": 0,
                        "task": project.task_type, "multi_label": project.multi_label,
                        "classes": [{"name": c.name, "index": c.index} for c in classes],
                        "samples": [{k: v for k, v in s.items() if not k.startswith("_")} for s in samples]}
        fd, tmp_name = tempfile.mkstemp(suffix=".zip", prefix="dataset_export_")
        os.close(fd)
        tmp = Path(tmp_name)
        storage = self.c.storage
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for s in manifest["samples"]:
                ext = PurePosixPath(s["image"]).suffix
                fname = f"{s['id']}{ext}"
                split = s["split"]
                if fmt == "imagefolder":
                    if not s.get("labels"):
                        continue
                    for label in s["labels"]:
                        zf.writestr(f"{split}/{sanitize_filename(label)}/{fname}", storage.get_bytes(s["image"]))
                elif fmt == "anomalib_folder":
                    label = s.get("anomaly_label")
                    if not label:
                        continue
                    folder_split = "train" if split == "train" else "test"
                    if label == "normal":
                        zf.writestr(f"{folder_split}/good/{fname}", storage.get_bytes(s["image"]))
                    else:
                        cat = sanitize_filename(s.get("defect_category") or "defect")
                        zf.writestr(f"test/{cat}/{fname}", storage.get_bytes(s["image"]))
                        if s.get("mask"):
                            zf.writestr(f"ground_truth/{cat}/{s['id']}_mask.png", storage.get_bytes(s["mask"]))
                elif fmt == "segmentation_pairs":
                    if not s.get("mask"):
                        continue
                    zf.writestr(f"{split}/images/{fname}", storage.get_bytes(s["image"]))
                    zf.writestr(f"{split}/masks/{s['id']}.png", storage.get_bytes(s["mask"]))
                else:  # manifest: portable copy of the internal representation
                    zf.writestr(f"images/{fname}", storage.get_bytes(s["image"]))
                    if s.get("mask"):
                        zf.writestr(f"masks/{s['id']}.png", storage.get_bytes(s["mask"]))
            if fmt == "manifest":
                portable = dict(manifest)
                portable["samples"] = [{**s, "image": f"images/{s['id']}{PurePosixPath(s['image']).suffix}",
                                        "mask": f"masks/{s['id']}.png" if s.get("mask") else None}
                                       for s in manifest["samples"]]
                zf.writestr("manifest.json", json.dumps(portable, indent=1))
            else:
                zf.writestr("classes.json", json.dumps(manifest["classes"], indent=1))
        return tmp
