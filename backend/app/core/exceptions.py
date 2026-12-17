"""Domain exceptions. Services raise these; the API layer maps them to HTTP responses."""
from __future__ import annotations

from typing import Any


class PlatformError(Exception):
    status_code = 400
    code = "platform_error"

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(PlatformError):
    status_code = 404
    code = "not_found"


class ConflictError(PlatformError):
    status_code = 409
    code = "conflict"


class ValidationFailed(PlatformError):
    status_code = 422
    code = "validation_failed"


class UnsupportedOperation(PlatformError):
    status_code = 400
    code = "unsupported"


class SecurityViolation(PlatformError):
    status_code = 400
    code = "security_violation"


class PayloadTooLarge(PlatformError):
    status_code = 413
    code = "payload_too_large"


class DependencyUnavailable(PlatformError):
    status_code = 503
    code = "dependency_unavailable"
