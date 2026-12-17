"""vision-runtime: run models exported by the Vision Platform without the training stack.

    from vision_runtime import VisionModel
    model = VisionModel.load("./model_export")
    result = model.predict("./image.jpg")
"""
from __future__ import annotations

__version__ = "0.1.0"

from vision_runtime.exceptions import (  # noqa: E402
    BackendUnavailableError,
    InputError,
    ManifestError,
    ModelLoadError,
    UnsupportedModelError,
    VisionRuntimeError,
)
from vision_runtime.manifest import Manifest, load_manifest, parse_manifest  # noqa: E402
from vision_runtime.model import VisionModel  # noqa: E402
from vision_runtime.results import (  # noqa: E402
    AnomalyResult,
    ClassificationResult,
    ClassPrediction,
    PredictionResult,
    SegmentationResult,
)

__all__ = [
    "__version__", "VisionModel", "Manifest", "load_manifest", "parse_manifest",
    "PredictionResult", "ClassificationResult", "ClassPrediction", "AnomalyResult", "SegmentationResult",
    "VisionRuntimeError", "ManifestError", "ModelLoadError", "BackendUnavailableError", "InputError",
    "UnsupportedModelError",
]
