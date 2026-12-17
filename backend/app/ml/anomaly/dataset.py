"""Anomaly dataset handling: split policy and the Anomalib Folder layout adapter."""
from __future__ import annotations

import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from app.ml.contracts import DatasetAdapter
from app.ml.datasets.snapshot import DatasetSnapshot, Sample


@dataclass
class AnomalySplits:
    train: list[Sample]  # normal only
    val: list[Sample]  # normal + anomalous (threshold calibration / metrics)
    test: list[Sample]  # normal + anomalous (final evaluation); may equal val
    warnings: list[str] = field(default_factory=list)


def make_anomaly_splits(snapshot: DatasetSnapshot, holdout: float, seed: int) -> AnomalySplits:
    """Anomaly-specific split policy.

    * training uses only normal images,
    * anomalous images placed in 'train' are moved to evaluation,
    * unassigned normal images are split train / hold-out by `holdout`,
    * unassigned anomalous images go to evaluation.
    """
    usable = snapshot.usable_samples()
    warnings: list[str] = []
    rng = random.Random(seed)
    train, val, test = [], [], []
    unassigned_normal = sorted((s for s in usable if s.split == "unassigned" and s.anomaly_label == "normal"),
                               key=lambda s: s.id)
    rng.shuffle(unassigned_normal)
    n_hold = int(round(len(unassigned_normal) * holdout)) if len(unassigned_normal) > 1 else 0
    held = {s.id for s in unassigned_normal[:n_hold]}
    moved = 0
    for s in usable:
        if s.anomaly_label == "anomalous":
            if s.split == "train":
                moved += 1
            (test if s.split == "test" else val).append(s)
        elif s.split == "train" or (s.split == "unassigned" and s.id not in held):
            train.append(s)
        elif s.split == "test":
            test.append(s)
        else:
            val.append(s)
    if moved:
        warnings.append(f"{moved} anomalous image(s) in the train split were moved to evaluation")
    if not test:
        test = list(val)
    if not val:
        val = list(test)
    return AnomalySplits(train=train, val=val, test=test, warnings=warnings)


class AnomalibFolderAdapter(DatasetAdapter):
    """Materializes a snapshot into Anomalib's Folder layout:

        root/normal_train/*   root/normal_test/*   root/abnormal/*   root/masks/* (same stems as abnormal)
    Masks are only provided when *every* anomalous evaluation image has one (Anomalib requirement).
    """

    def prepare(self, snapshot: DatasetSnapshot, target_dir: Path, **options) -> dict:
        splits: AnomalySplits = options["splits"]
        root = Path(target_dir)
        if root.exists():
            shutil.rmtree(root)
        dirs = {k: root / k for k in ("normal_train", "normal_test", "abnormal", "masks")}
        for d in dirs.values():
            d.mkdir(parents=True)

        evaluation = {s.id: s for s in [*splits.val, *splits.test]}.values()
        anomalous = [s for s in evaluation if s.anomaly_label == "anomalous"]
        use_masks = bool(anomalous) and all(s.mask_path for s in anomalous)

        def place(sample: Sample, folder: Path, idx: int) -> Path:
            dest = folder / f"{idx:06d}_{sample.id}{sample.image_path.suffix.lower()}"
            _link_or_copy(sample.image_path, dest)
            return dest

        for i, s in enumerate(splits.train):
            place(s, dirs["normal_train"], i)
        for i, s in enumerate(evaluation):
            if s.anomaly_label == "anomalous":
                dest = place(s, dirs["abnormal"], i)
                if use_masks:
                    _binarize_mask(s.mask_path, dirs["masks"] / f"{dest.stem}.png")  # type: ignore[arg-type]
            else:
                place(s, dirs["normal_test"], i)
        return {
            "root": root,
            "normal_dir": "normal_train",
            "normal_test_dir": "normal_test" if any(dirs["normal_test"].iterdir()) else None,
            "abnormal_dir": "abnormal" if anomalous else None,
            "mask_dir": "masks" if use_masks else None,
            "has_masks": use_masks,
        }


def _link_or_copy(src: Path, dest: Path) -> None:
    try:
        dest.hardlink_to(src)
    except (OSError, NotImplementedError):
        shutil.copyfile(src, dest)


def _binarize_mask(src: Path, dest: Path) -> None:
    from PIL import Image

    with Image.open(src) as m:
        m.convert("L").point(lambda v: 255 if v > 127 else 0).save(dest)
