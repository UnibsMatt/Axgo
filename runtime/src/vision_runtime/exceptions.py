"""Consistent exception hierarchy for the runtime."""
from __future__ import annotations


class VisionRuntimeError(Exception):
    """Base class of every error raised by vision-runtime."""


class ManifestError(VisionRuntimeError):
    """The manifest is missing, malformed, or uses an unsupported version."""


class ModelLoadError(VisionRuntimeError):
    """The model package or model file could not be loaded."""


class BackendUnavailableError(VisionRuntimeError):
    """A required inference backend / execution provider is not installed or usable."""

    def __init__(self, message: str, extra: str | None = None) -> None:
        if extra:
            message = f"{message} Install it with: pip install \"vision-runtime[{extra}]\""
        super().__init__(message)
        self.extra = extra


class InputError(VisionRuntimeError, ValueError):
    """The provided image input is invalid."""


class UnsupportedModelError(VisionRuntimeError):
    """The model (task, format, or architecture) is not supported by this runtime."""
