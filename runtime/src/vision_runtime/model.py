"""High-level API: ``VisionModel.load(path).predict(image)``."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from vision_runtime.backends import RuntimeBackend, select_backend
from vision_runtime.exceptions import InputError, UnsupportedModelError
from vision_runtime.loader import ModelPackage, open_package
from vision_runtime.manifest import InputSpec, Manifest
from vision_runtime.postprocessing import get_postprocessor
from vision_runtime.preprocessing import ImageInput, preprocess_image
from vision_runtime.results import PredictionResult
from vision_runtime.tasks import split_batch

_OVERRIDE_KEYS = {"threshold", "pixel_threshold", "top_k"}


class VisionModel:
    """A loaded, ready-to-run exported model. Preprocessing and postprocessing come from the manifest."""

    def __init__(self, package: ModelPackage, backend: RuntimeBackend, device: str,
                 providers: Sequence[Any] | None, backend_name: str | None) -> None:
        self._package = package
        self._backend = backend
        self._requested_device = device
        self._providers = providers
        self._backend_name = backend_name
        self._postprocess = get_postprocessor(package.manifest.postprocessing.type)

    # ---- construction --------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, device: str = "auto", providers: Sequence[Any] | None = None,
             backend: str | None = None, warmup: bool = False) -> "VisionModel":
        """Load an export directory, its ``manifest.json``, or a ``.zip`` bundle.

        Args:
            device: ``"auto"`` (GPU if usable, else CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
            providers: explicit ONNX Runtime execution providers (override ``device``).
            backend: force a backend (``"onnxruntime"`` or ``"pytorch"``); default follows the manifest.
            warmup: run one dummy inference after loading.
        """
        package = open_package(path)
        runtime_backend = cls._create_backend(package, device, providers, backend)
        model = cls(package, runtime_backend, device, providers, backend)
        if warmup:
            model.warmup()
        return model

    @staticmethod
    def _create_backend(package: ModelPackage, device: str, providers, backend_name) -> RuntimeBackend:
        if package.manifest.task not in ("classification", "anomaly", "segmentation"):
            raise UnsupportedModelError(f"Unsupported task {package.manifest.task!r}")
        runtime_backend = select_backend(package.manifest, backend_name)
        runtime_backend.load(package.model_path, package.manifest, device=device, providers=providers)
        return runtime_backend

    def to(self, device: str, providers: Sequence[Any] | None = None) -> "VisionModel":
        """Reload the model on another device (e.g. ``model.to("cpu")``). Returns self."""
        self._backend = self._create_backend(self._package, device, providers, self._backend_name)
        self._requested_device = device
        self._providers = providers
        return self

    # ---- properties ------------------------------------------------------------------------------
    @property
    def manifest(self) -> Manifest:
        return self._package.manifest

    @property
    def task(self) -> str:
        return self.manifest.task

    @property
    def class_names(self) -> list[str]:
        return list(self.manifest.classes)

    @property
    def input_spec(self) -> InputSpec:
        return self.manifest.input

    @property
    def device(self) -> str:
        return self._backend.device

    @property
    def backend(self) -> RuntimeBackend:
        return self._backend

    @property
    def metadata(self) -> dict[str, Any]:
        m = self.manifest
        return {
            "model_id": m.model_id, "model_version": m.model_version, "name": m.name, "task": m.task,
            "framework": m.framework, "architecture": m.architecture, "export_format": m.export_format,
            "classes": list(m.classes), "input": {"name": m.input.name, "shape": list(m.input.shape),
                                                  "dtype": m.input.dtype, "color_space": m.input.color_space},
            "outputs": [{"name": o.name, "kind": o.kind} for o in m.outputs],
            "postprocessing": m.postprocessing.type, "metrics": m.metrics, "training": m.training,
            "backend": self._backend.info(), "package_metadata": self._package.metadata,
        }

    def __repr__(self) -> str:
        m = self.manifest
        return (f"VisionModel(task={m.task!r}, architecture={m.architecture!r}, format={m.export_format!r}, "
                f"backend={self._backend.name!r}, device={self.device!r}, classes={len(m.classes)})")

    # ---- inference -------------------------------------------------------------------------------
    def warmup(self, runs: int = 1) -> None:
        h, w = self.manifest.preprocessing.resize
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        for _ in range(max(runs, 1)):
            self._infer([dummy], "RGB", {})

    def predict(self, image: ImageInput, device: str | None = None, color_order: str = "RGB",
                **overrides: Any) -> PredictionResult:
        """Predict a single image (path, PIL image, or NumPy array; ``color_order="BGR"`` for OpenCV arrays).

        ``overrides`` may set ``threshold``, ``pixel_threshold`` or ``top_k`` for this call.
        """
        if isinstance(image, (list, tuple)):
            raise InputError("predict() takes one image; use predict_batch() for several")
        self._maybe_switch(device)
        return self._infer([image], color_order, self._options(overrides))[0]

    def predict_batch(self, images: Iterable[ImageInput], batch_size: int | None = None, device: str | None = None,
                      color_order: str = "RGB", **overrides: Any) -> list[PredictionResult]:
        """Predict several images. Respects static batch sizes declared by the model."""
        images = list(images)
        if not images:
            return []
        self._maybe_switch(device)
        options = self._options(overrides)
        fixed = self.manifest.input.batch_size
        chunk = fixed if fixed is not None else (batch_size or len(images))
        if batch_size and fixed is None:
            chunk = batch_size
        results: list[PredictionResult] = []
        for start in range(0, len(images), chunk):
            results.extend(self._infer(images[start:start + chunk], color_order, options))
        return results

    __call__ = predict

    # ---- internals -------------------------------------------------------------------------------
    def _options(self, overrides: dict[str, Any]) -> dict[str, Any]:
        unknown = set(overrides) - _OVERRIDE_KEYS
        if unknown:
            raise TypeError(f"Unknown prediction option(s): {sorted(unknown)} (allowed: {sorted(_OVERRIDE_KEYS)})")
        return {k: v for k, v in overrides.items() if v is not None}

    def _maybe_switch(self, device: str | None) -> None:
        if device is None or device == self._requested_device:
            return
        self.to(device)

    def _infer(self, images: list[ImageInput], color_order: str, options: dict[str, Any]) -> list[PredictionResult]:
        manifest = self.manifest
        tensors, geometries = [], []
        for img in images:
            tensor, geometry = preprocess_image(img, manifest, color_order)
            tensors.append(tensor)
            geometries.append(geometry)
        fixed = manifest.input.batch_size
        if fixed is not None and len(tensors) != fixed:
            # Static-batch model: run one fixed-size batch at a time, padding the last one.
            outputs_per_chunk: list[PredictionResult] = []
            for start in range(0, len(tensors), fixed):
                chunk = tensors[start:start + fixed]
                real = len(chunk)
                chunk = chunk + [np.zeros_like(chunk[0])] * (fixed - real)
                outs = self._backend.run({manifest.input.name: np.stack(chunk)})
                samples = split_batch(outs, manifest, fixed)[:real]
                outputs_per_chunk.extend(
                    self._postprocess(s, manifest, g, options) for s, g in zip(samples, geometries[start:start + real]))
            return outputs_per_chunk
        outs = self._backend.run({manifest.input.name: np.stack(tensors)})
        samples = split_batch(outs, manifest, len(tensors))
        return [self._postprocess(s, manifest, g, options) for s, g in zip(samples, geometries)]
