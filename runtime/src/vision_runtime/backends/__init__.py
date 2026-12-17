"""Backend registry and selection."""
from __future__ import annotations

from vision_runtime.backends.base import RuntimeBackend
from vision_runtime.backends.onnx import ONNXRuntimeBackend
from vision_runtime.backends.pytorch import PyTorchBackend, register_builder
from vision_runtime.exceptions import BackendUnavailableError, UnsupportedModelError
from vision_runtime.manifest import Manifest

_BACKENDS: dict[str, type[RuntimeBackend]] = {}

_EXTRA_FOR = {"onnxruntime": "onnx", "pytorch": "pytorch"}


def register_backend(backend: type[RuntimeBackend]) -> type[RuntimeBackend]:
    _BACKENDS[backend.name] = backend
    return backend


register_backend(ONNXRuntimeBackend)
register_backend(PyTorchBackend)


def available_backends() -> dict[str, bool]:
    return {name: cls.available() for name, cls in _BACKENDS.items()}


def select_backend(manifest: Manifest, preferred: str | None = None) -> RuntimeBackend:
    """Choose a backend compatible with the manifest.

    Order: explicit ``preferred`` → ``manifest.runtime.backend`` → any other installed backend supporting the format.
    """
    if preferred:
        cls = _BACKENDS.get(preferred)
        if cls is None:
            raise BackendUnavailableError(f"Unknown backend {preferred!r}; known: {sorted(_BACKENDS)}")
        if not cls.supports(manifest):
            raise UnsupportedModelError(
                f"Backend {preferred!r} cannot load export format {manifest.export_format!r}")
        if not cls.available():
            raise BackendUnavailableError(f"Backend {preferred!r} is not installed.", extra=_EXTRA_FOR.get(preferred))
        return cls()

    candidates = [c for c in _BACKENDS.values() if c.supports(manifest)]
    if not candidates:
        raise UnsupportedModelError(f"No runtime backend supports export format {manifest.export_format!r}")
    candidates.sort(key=lambda c: c.name != manifest.runtime.backend)
    for cls in candidates:
        if cls.available():
            return cls()
    wanted = candidates[0].name
    raise BackendUnavailableError(
        f"This model ({manifest.export_format}) needs the {wanted!r} backend, which is not installed.",
        extra=_EXTRA_FOR.get(wanted))


__all__ = [
    "RuntimeBackend", "ONNXRuntimeBackend", "PyTorchBackend", "register_backend", "register_builder",
    "available_backends", "select_backend",
]
