"""Registers anomaly adapters: the built-in feature_gaussian baseline and Anomalib models.

Light module: neither torch nor anomalib is imported here. Anomalib model availability is checked
against the installed package (capability discovery), so an API process without anomalib reports
the models as unavailable while GPU workers report them available via heartbeat.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.ml.anomaly.config import DraemConfig, EfficientAdConfig, FeatureGaussianConfig, PadimConfig, PatchcoreConfig
from app.ml.contracts import (
    Availability,
    DatasetRequirements,
    ExportFormat,
    ExportSpec,
    Exporter,
    ModelAdapter,
    ModelFamily,
    ModelInfo,
    OutputSpec,
    TensorSpec,
    TrainingCapabilities,
)
from app.ml.registry import register_model

_REQ = DatasetRequirements(task=ModelFamily.ANOMALY, min_images=4, requires_normal_images=True, supports_masks=True,
                           notes="Train on normal images; anomalous images (optionally with masks) are used for "
                                 "threshold calibration and evaluation.")
_OUTPUTS = [OutputSpec(name="anomaly_map", kind="anomaly_map", shape=["batch", 1, "H", "W"]),
            OutputSpec(name="anomaly_score", kind="anomaly_score", shape=["batch"])]
_METRICS = ["image_auroc", "image_f1", "image_precision", "image_recall", "pixel_auroc", "pixel_f1"]


@register_model
class FeatureGaussianAdapter(ModelAdapter):
    info = ModelInfo(
        family=ModelFamily.ANOMALY, name="feature_gaussian", display_name="Feature Gaussian (built-in)",
        framework="pytorch",
        description="Lightweight PaDiM-style baseline (ResNet features + per-location Gaussian). Trains in seconds, "
                    "fully ONNX exportable. Useful when Anomalib is not installed.",
        tasks=["anomaly_detection", "anomaly_segmentation"], tags=["builtin", "fast"],
        export_formats=[ExportFormat.ONNX.value, ExportFormat.TORCHSCRIPT.value],
        dataset_requirements=_REQ,
        capabilities=TrainingCapabilities(epoch_based=False, supports_pretrained=True, estimated_vram_mb=1024),
        evaluation_metrics=_METRICS,
        input_spec=TensorSpec(name="images", shape=["batch", 3, "H", "W"]),
        output_spec=_OUTPUTS,
    )
    config_model = FeatureGaussianConfig

    @classmethod
    def availability(cls) -> Availability:
        missing = [m for m in ("torch", "torchvision") if importlib.util.find_spec(m) is None]
        return Availability(available=not missing, reason=f"Missing packages: {', '.join(missing)}" if missing else None)

    def create_trainer(self, config: BaseModel):
        from app.ml.anomaly.feature_gaussian import FeatureGaussianTrainer

        return FeatureGaussianTrainer(config)  # type: ignore[arg-type]

    def create_evaluator(self, config: BaseModel):
        from app.ml.anomaly.feature_gaussian import FeatureGaussianEvaluator

        return FeatureGaussianEvaluator(config)  # type: ignore[arg-type]

    def build_export_spec(self, checkpoint_path: Path, model_meta: dict[str, Any], config: BaseModel) -> ExportSpec:
        from app.ml.anomaly.feature_gaussian import build_export_spec

        return build_export_spec(checkpoint_path)


@lru_cache(maxsize=1)
def _anomalib_status() -> tuple[bool, str | None, str | None, frozenset[str]]:
    if importlib.util.find_spec("anomalib") is None:
        return False, "anomalib is not installed in this process (it is installed in training workers)", None, frozenset()
    try:
        import anomalib
        from anomalib import models
    except Exception as exc:  # pragma: no cover
        return False, f"anomalib import failed: {exc!r}", None, frozenset()
    from app.ml.anomaly.anomalib_impl import MODEL_CLASSES

    present = frozenset(k for k, cls in MODEL_CLASSES.items() if hasattr(models, cls))
    return True, None, getattr(anomalib, "__version__", "?"), present


def _openvino_available() -> bool:
    return importlib.util.find_spec("openvino") is not None


class AnomalibAdapter(ModelAdapter):
    anomalib_name: str = ""

    @classmethod
    def availability(cls) -> Availability:
        ok, reason, version, present = _anomalib_status()
        if not ok:
            return Availability(available=False, reason=reason)
        if cls.anomalib_name not in present:
            return Availability(available=False, reason=f"Model not found in anomalib {version}",
                                details={"anomalib_version": version})
        return Availability(available=True, details={"anomalib_version": version})

    def create_trainer(self, config: BaseModel):
        from app.ml.anomaly.anomalib_impl import AnomalibTrainer

        return AnomalibTrainer(self.anomalib_name, config)

    def create_evaluator(self, config: BaseModel):
        from app.ml.anomaly.anomalib_impl import AnomalibEvaluator

        return AnomalibEvaluator()

    def custom_exporters(self) -> dict[str, Exporter]:
        from app.ml.anomaly.anomalib_impl import AnomalibOnnxExporter, LightningCheckpointExporter

        return {"onnx": AnomalibOnnxExporter(self.anomalib_name),
                "lightning_checkpoint": LightningCheckpointExporter()}

    def supported_export_formats(self) -> list[str]:
        return [f for f in self.info.export_formats if f != ExportFormat.OPENVINO.value or _openvino_available()]


def _anomalib_adapter(name: str, display: str, config: type[BaseModel], desc: str, vram: int, epoch_based: bool,
                      notes: str = "") -> type[AnomalibAdapter]:
    info = ModelInfo(
        family=ModelFamily.ANOMALY, name=name, display_name=display, framework="anomalib", description=desc,
        tasks=["anomaly_detection", "anomaly_segmentation"], tags=["anomalib"],
        export_formats=[ExportFormat.ONNX.value, ExportFormat.LIGHTNING_CHECKPOINT.value],
        dataset_requirements=_REQ,
        capabilities=TrainingCapabilities(epoch_based=epoch_based, supports_pretrained=True, estimated_vram_mb=vram,
                                          cpu_feasible=not epoch_based, notes=notes),
        evaluation_metrics=_METRICS,
        input_spec=TensorSpec(name="input", shape=[1, 3, "H", "W"]),
        output_spec=[OutputSpec(name="pred_score", kind="anomaly_score"), OutputSpec(name="anomaly_map", kind="anomaly_map"),
                     OutputSpec(name="pred_label", kind="anomaly_label"), OutputSpec(name="pred_mask", kind="anomaly_mask")],
    )
    cls_name = "".join(p.title() for p in name.split("_")) + "AnomalibAdapter"
    return register_model(type(cls_name, (AnomalibAdapter,), {"info": info, "config_model": config,
                                                              "anomalib_name": name, "__module__": __name__}))


_anomalib_adapter("patchcore", "PatchCore", PatchcoreConfig,
                  "Memory bank of patch features with coreset subsampling. Single epoch, strong localization.",
                  4096, False)
_anomalib_adapter("padim", "PaDiM", PadimConfig,
                  "Per-patch multivariate Gaussian over CNN features. Single epoch, fast.", 3072, False)
_anomalib_adapter("efficient_ad", "EfficientAD", EfficientAdConfig,
                  "Student-teacher + autoencoder; very fast inference. Multi-epoch training.", 6144, True,
                  notes="Downloads ImageNette on first use (network required).")
_anomalib_adapter("draem", "DRAEM", DraemConfig,
                  "Reconstruction + discriminative segmentation trained with synthetic anomalies.", 6144, True,
                  notes="Downloads DTD textures on first use (network required).")
