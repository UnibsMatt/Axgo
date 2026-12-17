"""Task handlers: map raw outputs (by manifest output *kind*) to standardized results.

Importing this package registers the built-in postprocessors.
"""
from __future__ import annotations

import numpy as np

from vision_runtime.manifest import Manifest
from vision_runtime.tasks import anomaly, classification, segmentation  # noqa: F401  (registration)


def split_batch(outputs: dict[str, np.ndarray], manifest: Manifest, batch_size: int) -> list[dict[str, np.ndarray]]:
    """Slice batched outputs into per-sample dicts keyed by output *kind* (first output wins per kind)."""
    per_sample: list[dict[str, np.ndarray]] = [{} for _ in range(batch_size)]
    for spec in manifest.outputs:
        if spec.name not in outputs:
            continue
        value = np.asarray(outputs[spec.name])
        if value.ndim == 0:
            value = value.reshape(1)
        if value.shape[0] != batch_size:
            if batch_size == 1:
                value = value[None]
            else:
                raise ValueError(f"Output {spec.name!r} has batch dimension {value.shape[0]}, expected {batch_size}")
        for i in range(batch_size):
            per_sample[i].setdefault(spec.kind, value[i])
    return per_sample


__all__ = ["split_batch"]
