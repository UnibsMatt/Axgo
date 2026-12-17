"""Helpers for adapter config models."""
from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, create_model


def with_defaults(base: type[BaseModel], name: str, **defaults: Any) -> type[BaseModel]:
    """Subclass `base` changing only default values, keeping validators/constraints/descriptions."""
    fields: dict[str, Any] = {}
    for field_name, value in defaults.items():
        info = copy.copy(base.model_fields[field_name])
        info.default = value
        info.default_factory = None
        fields[field_name] = (base.model_fields[field_name].annotation, info)
    return create_model(name, __base__=base, **fields)
