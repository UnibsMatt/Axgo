"""Postprocessing registry keyed by ``manifest.postprocessing.type``.

A postprocessor receives the per-sample outputs grouped by *kind* (see ``tasks``), the manifest, the
image Geometry and user overrides, and returns a PredictionResult. Register your own with
``register_postprocessor("my_type", fn)``.
"""
from __future__ import annotations

from typing import Any, Callable, Protocol

import numpy as np

from vision_runtime.exceptions import UnsupportedModelError
from vision_runtime.manifest import Manifest
from vision_runtime.preprocessing import Geometry
from vision_runtime.results import PredictionResult


class Postprocessor(Protocol):
    def __call__(self, outputs: dict[str, np.ndarray], manifest: Manifest, geometry: Geometry,
                 options: dict[str, Any]) -> PredictionResult: ...


_POSTPROCESSORS: dict[str, Postprocessor] = {}


def register_postprocessor(type_name: str, fn: Postprocessor | None = None):
    """Register a postprocessor (usable as a decorator)."""

    def deco(func: Postprocessor) -> Postprocessor:
        _POSTPROCESSORS[type_name] = func
        return func

    return deco(fn) if fn is not None else deco


def get_postprocessor(type_name: str) -> Postprocessor:
    # Built-in task handlers register themselves on import.
    from vision_runtime import tasks  # noqa: F401

    try:
        return _POSTPROCESSORS[type_name]
    except KeyError:
        raise UnsupportedModelError(
            f"No postprocessor registered for type {type_name!r} (known: {sorted(_POSTPROCESSORS)})") from None


def registered_postprocessors() -> list[str]:
    from vision_runtime import tasks  # noqa: F401

    return sorted(_POSTPROCESSORS)


# ---- math helpers ---------------------------------------------------------------------------------
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (0.5 * (1.0 + np.tanh(0.5 * x))).astype(np.float32)  # numerically stable


def min_max_normalize(x: np.ndarray | float, vmin: float, vmax: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    span = float(vmax) - float(vmin)
    if span <= 0:
        return (x >= vmax).astype(np.float32)
    return np.clip((x - np.float32(vmin)) / np.float32(span), 0.0, 1.0).astype(np.float32)


Normalizer = Callable[[np.ndarray], np.ndarray]


def anomaly_normalizers(params: dict[str, Any]) -> tuple[Normalizer, Normalizer]:
    """Return (score_normalizer, map_normalizer) from ``postprocessing.params.normalization``."""
    norm = params.get("normalization") or {"method": "none"}
    method = norm.get("method", "none") if isinstance(norm, dict) else str(norm)
    if method == "none":
        ident: Normalizer = lambda v: np.asarray(v, dtype=np.float32)  # noqa: E731
        return ident, ident
    if method == "min_max":
        smin, smax = norm.get("score_min"), norm.get("score_max")
        mmin, mmax = norm.get("map_min", smin), norm.get("map_max", smax)
        if smin is None or smax is None:
            if mmin is None or mmax is None:
                raise UnsupportedModelError("min_max normalization requires score_min/score_max (or map_min/map_max)")
            smin, smax = mmin, mmax
        return (lambda v: min_max_normalize(v, smin, smax)), (lambda v: min_max_normalize(v, mmin, mmax))
    raise UnsupportedModelError(f"Unknown anomaly normalization method {method!r}")


__all__ = [
    "Postprocessor", "register_postprocessor", "get_postprocessor", "registered_postprocessors",
    "softmax", "sigmoid", "min_max_normalize", "anomaly_normalizers",
]
