"""Plugin registry for model adapters.

Registration:
    @register_model
    class MyAdapter(ModelAdapter): info = ModelInfo(...); config_model = MyConfig

Discovery sources (in order):
  1. built-in plugin packages listed in BUILTIN_PLUGIN_MODULES,
  2. modules from settings.plugin_modules / env PLUGIN_MODULES,
  3. installed distributions exposing the entry-point group "vision_platform.models".
Importing a plugin module is all that is required: the decorator registers it.
"""
from __future__ import annotations

import importlib
import logging
import threading
from importlib import metadata
from typing import Iterable

from app.core.exceptions import NotFoundError, ValidationFailed
from app.ml.contracts.interfaces import ModelAdapter

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "vision_platform.models"
BUILTIN_PLUGIN_MODULES = (
    "app.ml.classification.plugin",
    "app.ml.anomaly.plugin",
    "app.ml.segmentation.plugin",
)


class ModelRegistry:
    def __init__(self) -> None:
        self._adapters: dict[str, type[ModelAdapter]] = {}
        self._lock = threading.RLock()
        self._discovered = False
        self.load_errors: dict[str, str] = {}

    def register(self, adapter: type[ModelAdapter]) -> type[ModelAdapter]:
        if not getattr(adapter, "info", None) or not getattr(adapter, "config_model", None):
            raise TypeError(f"{adapter.__name__} must define `info` and `config_model`")
        key = adapter.info.key
        with self._lock:
            existing = self._adapters.get(key)
            if existing is not None and existing is not adapter:
                if (existing.__module__, existing.__qualname__) != (adapter.__module__, adapter.__qualname__):
                    raise ValueError(f"Model '{key}' already registered by {existing.__module__}.{existing.__qualname__}")
            self._adapters[key] = adapter
        return adapter

    def unregister(self, family: str, name: str) -> None:
        with self._lock:
            self._adapters.pop(f"{family}/{name}", None)

    def discover(self, extra_modules: Iterable[str] = ()) -> "ModelRegistry":
        with self._lock:
            if self._discovered and not extra_modules:
                return self
            for module in (*BUILTIN_PLUGIN_MODULES, *extra_modules):
                self._import(module)
            try:
                eps = metadata.entry_points(group=ENTRY_POINT_GROUP)
            except Exception:  # pragma: no cover
                eps = []
            for ep in eps:
                try:
                    obj = ep.load()
                    if isinstance(obj, type) and issubclass(obj, ModelAdapter):
                        self.register(obj)
                except Exception as exc:  # a broken plugin must not take the platform down
                    self.load_errors[ep.name] = repr(exc)
                    logger.exception("Failed to load plugin entry point %s", ep.name)
            self._discovered = True
        return self

    def _import(self, module: str) -> None:
        try:
            importlib.import_module(module)
        except Exception as exc:
            self.load_errors[module] = repr(exc)
            logger.exception("Failed to import plugin module %s", module)

    def get(self, family: str, name: str) -> type[ModelAdapter]:
        adapter = self._adapters.get(f"{family}/{name}")
        if adapter is None:
            raise NotFoundError(f"Unknown model '{family}/{name}'")
        return adapter

    def create(self, family: str, name: str, *, require_available: bool = True) -> ModelAdapter:
        adapter_cls = self.get(family, name)
        if require_available:
            avail = adapter_cls.availability()
            if not avail.available:
                raise ValidationFailed(f"Model '{family}/{name}' is not available: {avail.reason}")
        return adapter_cls()

    def list(self, family: str | None = None) -> list[type[ModelAdapter]]:
        items = [a for a in self._adapters.values() if family is None or a.info.family.value == family]
        return sorted(items, key=lambda a: (a.info.family.value, a.info.name))

    def families(self) -> list[str]:
        return sorted({a.info.family.value for a in self._adapters.values()})


_registry = ModelRegistry()


def get_registry() -> ModelRegistry:
    return _registry


def register_model(adapter: type[ModelAdapter]) -> type[ModelAdapter]:
    """Class decorator registering an adapter with the global registry."""
    return _registry.register(adapter)
