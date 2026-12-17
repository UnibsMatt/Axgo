"""Registers semantic segmentation adapters (U-Net, DeepLabV3). Light module."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from pydantic import BaseModel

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
from app.ml.segmentation.config import SegmentationConfig


class TorchSegmentationAdapter(ModelAdapter):
    architecture: str = ""

    @classmethod
    def availability(cls) -> Availability:
        missing = [m for m in ("torch", "torchvision") if importlib.util.find_spec(m) is None]
        return Availability(available=not missing, reason=f"Missing packages: {', '.join(missing)}" if missing else None)

    def create_trainer(self, config: BaseModel):
        from app.ml.segmentation.trainer import SegmentationTrainer

        return SegmentationTrainer(self.architecture, config)  # type: ignore[arg-type]

    def create_evaluator(self, config: BaseModel):
        from app.ml.segmentation.trainer import SegmentationEvaluator

        return SegmentationEvaluator(config)  # type: ignore[arg-type]

    def build_export_spec(self, checkpoint_path: Path, model_meta: dict[str, Any], config: BaseModel) -> ExportSpec:
        from app.ml.segmentation.trainer import build_export_spec

        return build_export_spec(checkpoint_path)


_SPECS = [
    ("unet", "U-Net", "Compact U-Net trained from scratch; good for small industrial datasets.", 2048,
     {"pretrained": False}),
    ("deeplabv3_mobilenet_v3_large", "DeepLabV3 (MobileNetV3-L)", "Torchvision DeepLabV3, mobile backbone.", 3072, {}),
    ("deeplabv3_resnet50", "DeepLabV3 (ResNet-50)", "Torchvision DeepLabV3, ResNet-50 backbone.", 6144,
     {"batch_size": 4}),
]

for _name, _display, _desc, _vram, _defaults in _SPECS:
    _cfg = with_defaults(SegmentationConfig, f"{_name.title().replace('_', '')}SegConfig", **_defaults) \
        if _defaults else SegmentationConfig
    _info = ModelInfo(
        family=ModelFamily.SEGMENTATION, name=_name, display_name=_display, framework="pytorch", description=_desc,
        tasks=["semantic_segmentation"], tags=["torchvision"] if "deeplab" in _name else ["builtin"],
        export_formats=[ExportFormat.ONNX.value, ExportFormat.TORCHSCRIPT.value, ExportFormat.STATE_DICT.value],
        dataset_requirements=DatasetRequirements(task=ModelFamily.SEGMENTATION, min_images=4, requires_masks=True,
                                                 supports_masks=True,
                                                 notes="Masks are single-channel PNGs whose pixel value is the class index."),
        capabilities=TrainingCapabilities(supports_early_stopping=True, supports_pretrained="deeplab" in _name,
                                          supports_mixed_precision=True, estimated_vram_mb=_vram),
        evaluation_metrics=["mean_iou", "mean_dice", "pixel_accuracy"],
        input_spec=TensorSpec(name="images", shape=["batch", 3, "H", "W"]),
        output_spec=[OutputSpec(name="logits", kind="segmentation_logits", shape=["batch", "num_classes", "H", "W"])],
    )
    register_model(type(f"{_name.title().replace('_', '')}SegmentationAdapter", (TorchSegmentationAdapter,),
                        {"info": _info, "config_model": _cfg, "architecture": _name, "__module__": __name__}))
