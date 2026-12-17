"""Framework-independent dataset representation consumed by the ML engine."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

SPLITS = ("train", "val", "test", "unassigned")


@dataclass
class Sample:
    id: str
    image_path: Path
    split: str = "unassigned"
    labels: list[str] = field(default_factory=list)
    anomaly_label: str | None = None
    mask_path: Path | None = None
    defect_category: str | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class DatasetSnapshot:
    task: str
    classes: list[dict[str, Any]]
    samples: list[Sample]
    multi_label: bool = False
    dataset_id: str = ""
    version: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def class_names(self) -> list[str]:
        return [c["name"] for c in sorted(self.classes, key=lambda c: c["index"])]

    def usable_samples(self) -> list[Sample]:
        """Samples carrying the annotation needed for this task."""
        if self.task == "classification":
            return [s for s in self.samples if s.labels]
        if self.task == "anomaly":
            return [s for s in self.samples if s.anomaly_label in ("normal", "anomalous")]
        if self.task == "segmentation":
            return [s for s in self.samples if s.mask_path is not None]
        return list(self.samples)

    def split(self, name: str) -> list[Sample]:
        return [s for s in self.usable_samples() if s.split == name]

    def class_counts(self) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for s in self.usable_samples():
            counter.update(s.labels)
        return dict(counter)

    def with_default_splits(self, val_ratio: float, test_ratio: float = 0.0, seed: int = 42) -> "DatasetSnapshot":
        """Assign 'unassigned' samples to train/val/test deterministically (stratified by first label)."""
        import random

        rng = random.Random(seed)
        groups: dict[str, list[Sample]] = {}
        for s in self.usable_samples():
            if s.split == "unassigned":
                key = s.labels[0] if s.labels else (s.anomaly_label or "_")
                groups.setdefault(key, []).append(s)
        for members in groups.values():
            members.sort(key=lambda s: s.id)
            rng.shuffle(members)
            n = len(members)
            n_val = int(round(n * val_ratio)) if n > 1 else 0
            n_test = int(round(n * test_ratio)) if n > 2 else 0
            for i, s in enumerate(members):
                s.split = "val" if i < n_val else ("test" if i < n_val + n_test else "train")
        return self

    @classmethod
    def from_manifest(cls, manifest: dict[str, Any], resolve: Callable[[str], Path]) -> "DatasetSnapshot":
        samples = [
            Sample(
                id=str(s["id"]),
                image_path=resolve(s["image"]),
                split=s.get("split", "unassigned"),
                labels=list(s.get("labels") or []),
                anomaly_label=s.get("anomaly_label"),
                mask_path=resolve(s["mask"]) if s.get("mask") else None,
                defect_category=s.get("defect_category"),
                width=s.get("width"),
                height=s.get("height"),
            )
            for s in manifest["samples"]
        ]
        return cls(
            task=manifest["task"],
            classes=list(manifest.get("classes") or []),
            samples=samples,
            multi_label=bool(manifest.get("multi_label", False)),
            dataset_id=str(manifest.get("dataset_id", "")),
            version=int(manifest.get("version", 0)),
            raw=manifest,
        )

    @classmethod
    def from_file(cls, path: Path, root: Path | None = None) -> "DatasetSnapshot":
        manifest = json.loads(Path(path).read_text())
        base = Path(root) if root else Path(path).parent
        return cls.from_manifest(manifest, lambda key: base / key)


def compute_stats(task: str, samples: Iterable[dict[str, Any]], class_names: list[str]) -> dict[str, Any]:
    """Statistics over snapshot-style sample dicts (shared by the dataset service and versions)."""
    samples = list(samples)
    per_split = Counter(s.get("split", "unassigned") for s in samples)
    per_class: Counter[str] = Counter()
    per_anomaly: Counter[str] = Counter()
    per_defect: Counter[str] = Counter()
    annotated = 0
    masks = 0
    for s in samples:
        labels = s.get("labels") or []
        per_class.update(labels)
        if s.get("anomaly_label"):
            per_anomaly[s["anomaly_label"]] += 1
        if s.get("defect_category"):
            per_defect[s["defect_category"]] += 1
        if s.get("mask"):
            masks += 1
        if (task == "classification" and labels) or (task == "anomaly" and s.get("anomaly_label")) or (
            task == "segmentation" and s.get("mask")
        ):
            annotated += 1
    widths = [s["width"] for s in samples if s.get("width")]
    heights = [s["height"] for s in samples if s.get("height")]
    return {
        "total": len(samples),
        "annotated": annotated,
        "unannotated": len(samples) - annotated,
        "per_split": {k: per_split.get(k, 0) for k in SPLITS},
        "per_class": {name: per_class.get(name, 0) for name in class_names},
        "per_anomaly_label": dict(per_anomaly),
        "per_defect_category": dict(per_defect),
        "with_masks": masks,
        "image_size": {
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
        },
    }
