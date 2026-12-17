"""PyTorch backend: TorchScript exports and state_dict exports of known architectures."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from vision_runtime.backends.base import RuntimeBackend
from vision_runtime.exceptions import BackendUnavailableError, ModelLoadError, UnsupportedModelError
from vision_runtime.manifest import Manifest

#: builder name -> callable(manifest) -> torch.nn.Module (uninitialised weights)
_BUILDERS: dict[str, Callable[[Manifest], Any]] = {}

TORCHVISION_CLASSIFIERS = ("resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small", "mobilenet_v3_large")


def register_builder(name: str, builder: Callable[[Manifest], Any]) -> None:
    """Register an architecture builder used to load ``pytorch_state_dict`` exports."""
    _BUILDERS[name] = builder


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise BackendUnavailableError("PyTorch is not installed.", extra="pytorch") from exc
    return torch


def _classification_builder(manifest: Manifest):
    """Rebuild a torchvision classifier with the head replaced the same way the platform does."""
    arch = manifest.architecture
    if arch not in TORCHVISION_CLASSIFIERS:
        raise UnsupportedModelError(
            f"No state_dict builder for architecture {arch!r} (supported: {list(TORCHVISION_CLASSIFIERS)}). "
            "Export the model as ONNX or TorchScript instead.")
    try:
        import torchvision
    except ImportError as exc:
        raise BackendUnavailableError("torchvision is required to rebuild this architecture.",
                                      extra="pytorch-state-dict") from exc
    from torch import nn

    kwargs = manifest.extra.get("architecture_kwargs", {})
    num_classes = int(kwargs.get("num_classes", len(manifest.classes)))
    dropout = float(kwargs.get("dropout", 0.0))
    model = getattr(torchvision.models, arch)(weights=None)
    last_name, last = None, None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_name, last = name, module
    head = nn.Sequential(nn.Dropout(dropout), nn.Linear(last.in_features, num_classes)) if dropout else nn.Linear(
        last.in_features, num_classes)
    parent = model
    *path, leaf = last_name.split(".")
    for part in path:
        parent = getattr(parent, part)
    setattr(parent, leaf, head)
    return model


register_builder("classification", _classification_builder)


def resolve_torch_device(device: str) -> str:
    torch = _torch()
    device = (device or "auto").lower()
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") or device == "gpu":
        if not torch.cuda.is_available():
            raise BackendUnavailableError(
                f"Device {device!r} requested but torch.cuda.is_available() is False. Install a CUDA build of PyTorch.")
        return device if ":" in device else "cuda:0"
    if device == "cpu":
        return "cpu"
    raise BackendUnavailableError(f"Unknown device {device!r}; use 'auto', 'cpu' or 'cuda[:N]'.")


class PyTorchBackend(RuntimeBackend):
    name = "pytorch"
    formats = ("torchscript", "pytorch_state_dict")

    def __init__(self) -> None:
        super().__init__()
        self.model = None

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("torch") is not None

    def load(self, model_path: Path, manifest: Manifest, device: str = "auto",
             providers: Sequence[str] | None = None) -> None:
        torch = _torch()
        self.device = resolve_torch_device(device)
        try:
            if manifest.export_format == "torchscript":
                if not hasattr(torch.jit, "load"):
                    raise UnsupportedModelError(
                        f"The installed PyTorch ({torch.__version__}) no longer ships TorchScript (torch.jit.load). "
                        "Use the ONNX export of this model, or install a PyTorch version with TorchScript support.")
                model = torch.jit.load(str(model_path), map_location=self.device)
            elif manifest.export_format == "pytorch_state_dict":
                builder_name = manifest.extra.get("builder")
                if builder_name not in _BUILDERS:
                    raise UnsupportedModelError(
                        f"pytorch_state_dict export needs a known architecture builder (extra.builder="
                        f"{builder_name!r}; registered: {sorted(_BUILDERS)}). Use the ONNX or TorchScript export.")
                model = _BUILDERS[builder_name](manifest)
                state = torch.load(str(model_path), map_location="cpu", weights_only=True)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                model.load_state_dict(state)
                model = model.to(self.device)
            else:
                raise UnsupportedModelError(f"PyTorch backend cannot load format {manifest.export_format!r}")
        except (UnsupportedModelError, BackendUnavailableError):
            raise
        except Exception as exc:
            raise ModelLoadError(f"PyTorch failed to load {model_path.name}: {exc}") from exc
        model.eval()
        self.model = model
        self.manifest = manifest

    @property
    def input_names(self) -> list[str]:
        return [self.manifest.input.name] if self.manifest else []

    @property
    def output_names(self) -> list[str]:
        return [o.name for o in self.manifest.outputs] if self.manifest else []

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        torch = _torch()
        if self.model is None or self.manifest is None:
            raise ModelLoadError("Backend not loaded")
        tensor = torch.from_numpy(np.ascontiguousarray(inputs[self.manifest.input.name])).to(self.device)
        with torch.inference_mode():
            out = self.model(tensor)
        names = self.output_names
        if isinstance(out, dict):
            values = [out[n] for n in names]
        elif isinstance(out, (tuple, list)):
            values = list(out)
        else:
            values = [out]
        if len(values) < len(names):
            raise ModelLoadError(f"Model returned {len(values)} outputs, manifest declares {len(names)}")
        return {n: v.detach().float().cpu().numpy() if v.is_floating_point() else v.detach().cpu().numpy()
                for n, v in zip(names, values)}
