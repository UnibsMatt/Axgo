"""Manifest construction + validation against the shared, versioned JSON schema."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.exceptions import ValidationFailed

MANIFEST_VERSION = "1.0"


@lru_cache(maxsize=4)
def _schema(schemas_dir: str) -> dict[str, Any]:
    return json.loads((Path(schemas_dir) / "model-manifest.schema.json").read_text(encoding="utf-8"))


def default_schemas_dir() -> Path:
    from app.core.config import get_settings

    return get_settings().schemas_dir


def validate_manifest(manifest: dict[str, Any], schemas_dir: Path | None = None) -> None:
    import jsonschema

    schema = _schema(str(schemas_dir or default_schemas_dir()))
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(manifest), key=lambda e: list(e.path))
    if errors:
        raise ValidationFailed("Export manifest does not match schema",
                               details=[{"path": "/".join(map(str, e.path)), "message": e.message} for e in errors])


def manifest_base(*, model_id: str, model_version: int | str, name: str, task: str, framework: str,
                  architecture: str, training: dict[str, Any] | None = None,
                  metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fields shared by every format; exporters add input/preprocessing/outputs/postprocessing/runtime."""
    return {
        "manifest_version": MANIFEST_VERSION,
        "model_id": model_id,
        "model_version": str(model_version),
        "name": name,
        "task": task,
        "framework": framework,
        "architecture": architecture,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training": training or {},
        "metrics": {k: v for k, v in (metrics or {}).items() if isinstance(v, (int, float))},
    }
