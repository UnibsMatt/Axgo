"""ONNX Runtime backend (CPU and CUDA execution providers)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

import numpy as np

from vision_runtime.backends.base import RuntimeBackend
from vision_runtime.exceptions import BackendUnavailableError, ModelLoadError
from vision_runtime.manifest import Manifest

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
TENSORRT = "TensorrtExecutionProvider"


def _ort():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise BackendUnavailableError("onnxruntime is not installed.", extra="onnx") from exc
    return ort


def available_providers() -> list[str]:
    if importlib.util.find_spec("onnxruntime") is None:
        return []
    return list(_ort().get_available_providers())


def resolve_providers(device: str, providers: Sequence[str] | None = None) -> tuple[list, str]:
    """Return (providers, resolved_device) for the requested device.

    - explicit ``providers`` override everything (device inferred from the first one),
    - ``auto``: CUDA if the provider is available, else CPU,
    - ``cuda`` / ``cuda:N``: requires CUDAExecutionProvider, else BackendUnavailableError,
    - ``cpu``: CPU only.
    """
    available = available_providers()
    if providers:
        names = [p[0] if isinstance(p, (tuple, list)) else p for p in providers]
        missing = [p for p in names if p not in available]
        if missing:
            raise BackendUnavailableError(
                f"Execution provider(s) {missing} not available. Available providers: {available}.",
                extra="onnx-gpu" if any(p in (CUDA, TENSORRT) for p in missing) else None,
            )
        return list(providers), "cuda" if names[0] in (CUDA, TENSORRT) else "cpu"
    device = (device or "auto").lower()
    if device == "auto":
        if CUDA in available:
            return [CUDA, CPU], "cuda:0"
        return [CPU], "cpu"
    if device.startswith("cuda") or device == "gpu":
        if CUDA not in available:
            raise BackendUnavailableError(
                f"Device {device!r} requested but ONNX Runtime has no CUDAExecutionProvider "
                f"(available: {available}). Install the GPU build and a compatible CUDA/cuDNN.",
                extra="onnx-gpu",
            )
        index = int(device.split(":")[1]) if ":" in device else 0
        return [(CUDA, {"device_id": index}), CPU], f"cuda:{index}"
    if device == "cpu":
        return [CPU], "cpu"
    raise BackendUnavailableError(f"Unknown device {device!r}; use 'auto', 'cpu' or 'cuda[:N]'.")


class ONNXRuntimeBackend(RuntimeBackend):
    name = "onnxruntime"
    formats = ("onnx",)

    def __init__(self) -> None:
        super().__init__()
        self.session = None
        self.providers: list = []

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("onnxruntime") is not None

    def load(self, model_path: Path, manifest: Manifest, device: str = "auto",
             providers: Sequence[str] | None = None, session_options=None) -> None:
        ort = _ort()
        resolved, self.device = resolve_providers(device, providers)
        options = session_options or ort.SessionOptions()
        try:
            self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=resolved)
        except Exception as exc:  # onnxruntime raises various internal exception types
            raise ModelLoadError(f"ONNX Runtime failed to load {model_path.name}: {exc}") from exc
        self.providers = self.session.get_providers()
        if self.device.startswith("cuda") and CUDA not in self.providers:
            # ORT silently falls back to CPU if CUDA libraries cannot be loaded.
            raise BackendUnavailableError(
                "CUDAExecutionProvider could not be initialised (check CUDA/cuDNN installation); "
                f"session providers: {self.providers}.", extra="onnx-gpu")
        self.manifest = manifest
        names = set(self.output_names)
        missing = [o.name for o in manifest.outputs if o.name not in names]
        if missing:
            raise ModelLoadError(f"Manifest outputs {missing} not produced by the ONNX model (outputs: {sorted(names)})")
        if manifest.input.name not in self.input_names:
            raise ModelLoadError(
                f"Manifest input {manifest.input.name!r} not found in the ONNX model (inputs: {self.input_names})")

    @property
    def input_names(self) -> list[str]:
        return [i.name for i in self.session.get_inputs()] if self.session else []

    @property
    def output_names(self) -> list[str]:
        return [o.name for o in self.session.get_outputs()] if self.session else []

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.session is None:
            raise ModelLoadError("Backend not loaded")
        names = self.output_names
        outputs = self.session.run(names, inputs)
        return {name: np.asarray(value) for name, value in zip(names, outputs)}

    def info(self) -> dict:
        return {**super().info(), "providers": self.providers}
