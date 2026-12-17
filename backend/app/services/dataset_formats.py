"""Dataset format adapters for import (upload/ZIP) and export, independent of any ML framework.

Import produces `ImportPlan`s: images with optional label / anomaly / mask / split information.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath

from app.core.security import is_image_name

SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
               "test": "test", "testing": "test"}
NORMAL_NAMES = {"good", "normal", "ok", "nominal", "pass"}
MASK_DIRS = {"ground_truth", "groundtruth", "masks", "mask", "gt", "labels"}
IMPORT_FORMATS = ("auto", "images", "imagefolder", "anomalib_folder", "segmentation_pairs")


@dataclass
class ImportEntry:
    path: PurePosixPath
    data: bytes
    labels: list[str] = field(default_factory=list)
    anomaly_label: str | None = None
    defect_category: str | None = None
    split: str | None = None
    mask: bytes | None = None


@dataclass
class ImportPlan:
    entries: list[ImportEntry]
    skipped: list[dict[str, str]]
    format: str


def _split_of(parts: tuple[str, ...]) -> str | None:
    for p in parts:
        if p.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[p.lower()]
    return None


def _strip_mask_suffix(stem: str) -> str:
    for suffix in ("_mask", "-mask", "_gt", "_label"):
        if stem.lower().endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _is_mask_path(path: PurePosixPath) -> bool:
    return any(p.lower() in MASK_DIRS for p in path.parts[:-1]) or _strip_mask_suffix(path.stem) != path.stem


def detect_format(task: str, paths: list[PurePosixPath]) -> str:
    nested = [p for p in paths if len(p.parts) > 1]
    if not nested:
        return "images"
    if task == "classification":
        return "imagefolder"
    if task == "anomaly":
        return "anomalib_folder"
    if task == "segmentation" and any(_is_mask_path(p) for p in paths):
        return "segmentation_pairs"
    return "images"


def plan_import(task: str, files: list[tuple[PurePosixPath, bytes]], fmt: str = "auto") -> ImportPlan:
    skipped = [{"name": str(p), "reason": "not an image"} for p, _ in files if not is_image_name(p.name)]
    files = [(p, d) for p, d in files if is_image_name(p.name)]
    if fmt == "auto":
        fmt = detect_format(task, [p for p, _ in files])
    if fmt == "imagefolder":
        return ImportPlan(_imagefolder(files), skipped, fmt)
    if fmt == "anomalib_folder":
        return _anomalib(files, skipped)
    if fmt == "segmentation_pairs":
        return _segmentation(files, skipped)
    return ImportPlan([ImportEntry(path=p, data=d, split=_split_of(p.parts[:-1])) for p, d in files], skipped, "images")


def _imagefolder(files) -> list[ImportEntry]:
    out = []
    for p, d in files:
        dirs = [x for x in p.parts[:-1] if x.lower() not in SPLIT_NAMES]
        out.append(ImportEntry(path=p, data=d, labels=[dirs[-1]] if dirs else [], split=_split_of(p.parts[:-1])))
    return out


def _anomalib(files, skipped) -> ImportPlan:
    masks: dict[tuple[str | None, str], bytes] = {}
    images = []
    for p, d in files:
        if _is_mask_path(p):
            parent = p.parts[-2] if len(p.parts) > 1 and p.parts[-2].lower() not in MASK_DIRS else None
            masks[(parent, _strip_mask_suffix(p.stem))] = d
            masks.setdefault((None, _strip_mask_suffix(p.stem)), d)
        else:
            images.append((p, d))
    entries = []
    used = 0
    for p, d in images:
        folder = p.parts[-2] if len(p.parts) > 1 else ""
        is_normal = folder.lower() in NORMAL_NAMES or folder == "" or folder.lower() in SPLIT_NAMES
        e = ImportEntry(path=p, data=d, split=_split_of(p.parts[:-1]))
        if folder == "":
            e.anomaly_label = None  # flat images: no label information
        elif is_normal:
            e.anomaly_label = "normal"
        else:
            e.anomaly_label = "anomalous"
            e.defect_category = folder
            mask = masks.get((folder, p.stem)) or masks.get((None, p.stem))
            if mask is not None:
                e.mask = mask
                used += 1
        entries.append(e)
    unused = sum(1 for k in masks if k[0] is not None) - used
    if unused > 0:
        skipped.append({"name": f"{unused} mask(s)", "reason": "no matching anomalous image"})
    return ImportPlan(entries, skipped, "anomalib_folder")


def _segmentation(files, skipped) -> ImportPlan:
    masks = {_strip_mask_suffix(p.stem): d for p, d in files if _is_mask_path(p)}
    entries = []
    for p, d in files:
        if _is_mask_path(p):
            continue
        entries.append(ImportEntry(path=p, data=d, mask=masks.get(p.stem), split=_split_of(p.parts[:-1])))
    return ImportPlan(entries, skipped, "segmentation_pairs")
