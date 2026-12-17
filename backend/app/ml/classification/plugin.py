"""Registers classification model adapters. Light module: no torch import at import time.

Adding an architecture = add a row to ARCHITECTURES and a builder in models.py, or subclass
TorchClassificationAdapter in your own package and decorate it with @register_model.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.ml.classification.config import ClassificationConfig
from app.ml.common.config_utils import with_defaults
from app.ml.contracts import (
    Availability,
    DatasetRequirements,
    ExportFormat,
    ExportSpec,
    ModelAdapter,
    ModelFamily,
    ModelInfo,
    OutputSpec,
    TensorSpec,
    TrainingCapabilities,
)
from app.ml.registry import register_model


class TorchClassificationAdapter(ModelAdapter):
    architecture: str = ""

    @classmethod
    def availability(cls) -> Availability:
        missing = [m for m in ("torch", "torchvision") if importlib.util.find_spec(m) is None]
        if missing:
            return Availability(available=False, reason=f"Missing packages: {', '.join(missing)}")
        return Availability(available=True)

    def create_trainer(self, config: BaseModel):
        from app.ml.classification.trainer import ClassificationTrainer

        return ClassificationTrainer(self.architecture, config)  # type: ignore[arg-type]

    def create_evaluator(self, config: BaseModel):
        from app.ml.classification.trainer import ClassificationEvaluator

        return ClassificationEvaluator(config)  # type: ignore[arg-type]

    def build_export_spec(self, checkpoint_path: Path, model_meta: dict[str, Any], config: BaseModel) -> ExportSpec:
        from app.ml.classification.trainer import build_export_spec

        return build_export_spec(checkpoint_path, model_meta)


ARCHITECTURES: list[dict[str, Any]] = [
    {"name": "tiny_cnn", "display": "Tiny CNN", "desc": "3-block CNN for quick experiments and CPU-only setups.",
     "vram": 512, "pretrained": False, "defaults": {"image_size": 64, "pretrained": False, "epochs": 15,
                                                    "batch_size": 32, "learning_rate": 3e-3}},
    {"name": "resnet18", "display": "ResNet-18", "desc": "Torchvision ResNet-18 with ImageNet transfer learning.",
     "vram": 2048, "pretrained": True, "defaults": {}},
    {"name": "resnet50", "display": "ResNet-50", "desc": "Torchvision ResNet-50, stronger but slower.",
     "vram": 4096, "pretrained": True, "defaults": {"batch_size": 16}},
    {"name": "efficientnet_b0", "display": "EfficientNet-B0", "desc": "Torchvision EfficientNet-B0.",
     "vram": 3072, "pretrained": True, "defaults": {}},
    {"name": "mobilenet_v3_small", "display": "MobileNetV3-Small", "desc": "Fast, edge-friendly.",
     "vram": 1024, "pretrained": True, "defaults": {}},
    {"name": "mobilenet_v3_large", "display": "MobileNetV3-Large", "desc": "Edge-friendly with higher accuracy.",
     "vram": 1536, "pretrained": True, "defaults": {}},
]


def _make_adapter(spec: dict[str, Any]) -> type[TorchClassificationAdapter]:
    config_model = (with_defaults(ClassificationConfig, f"{spec['name'].title().replace('_', '')}Config",
                                  **spec["defaults"]) if spec["defaults"] else ClassificationConfig)
    info = ModelInfo(
        family=ModelFamily.CLASSIFICATION,
        name=spec["name"],
        display_name=spec["display"],
        framework="pytorch",
        description=spec["desc"],
        tasks=["single_label_classification", "multi_label_classification"],
        tags=["torchvision"] if spec["name"] != "tiny_cnn" else ["builtin", "fast"],
        export_formats=[ExportFormat.ONNX.value, ExportFormat.TORCHSCRIPT.value, ExportFormat.STATE_DICT.value],
        dataset_requirements=DatasetRequirements(task=ModelFamily.CLASSIFICATION, min_images=4, min_classes=2,
                                                 min_images_per_class=5, supports_multi_label=True),
        capabilities=TrainingCapabilities(supports_early_stopping=True, supports_pretrained=spec["pretrained"],
                                          supports_mixed_precision=True, estimated_vram_mb=spec["vram"]),
        evaluation_metrics=["accuracy", "precision", "recall", "f1", "confusion_matrix"],
        input_spec=TensorSpec(name="images", shape=["batch", 3, "H", "W"], dtype="float32"),
        output_spec=[OutputSpec(name="logits", kind="logits", shape=["batch", "num_classes"])],
    )
    return type(f"{spec['name'].title().replace('_', '')}ClassificationAdapter", (TorchClassificationAdapter,),
                {"info": info, "config_model": config_model, "architecture": spec["name"],
                 "__module__": __name__})


for _spec in ARCHITECTURES:
    register_model(_make_adapter(_spec))
