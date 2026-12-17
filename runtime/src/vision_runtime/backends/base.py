"""Backend abstraction: a backend runs a model on preprocessed NumPy tensors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np

from vision_runtime.manifest import Manifest


class RuntimeBackend(ABC):
    #: identifier matched against ``manifest.runtime.backend``
    name: str = ""
    #: export formats this backend can load
    formats: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.manifest: Manifest | None = None
        self.device: str = "cpu"

    @classmethod
    @abstractmethod
    def available(cls) -> bool:
        """True if the backend's dependencies are importable."""

    @classmethod
    def supports(cls, manifest: Manifest) -> bool:
        return manifest.export_format in cls.formats

    @abstractmethod
    def load(self, model_path: Path, manifest: Manifest, device: str = "auto",
             providers: Sequence[str] | None = None) -> None: ...

    @abstractmethod
    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run inference. Returns outputs keyed by the manifest output names."""

    @property
    @abstractmethod
    def input_names(self) -> list[str]: ...

    @property
    @abstractmethod
    def output_names(self) -> list[str]: ...

    def info(self) -> dict:
        return {"backend": self.name, "device": self.device}
