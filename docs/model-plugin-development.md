# Adding a model (plugin development)

A new architecture is **one adapter class + registration**. No change to the training engine, API routes, dashboard
or runtime loader is needed: the dashboard renders the training form from your config schema, the engine calls your
trainer/evaluator, the exporters use your `ExportSpec`, and the runtime reads the manifest.

## 1. Config (drives the dashboard form)

```python
from typing import Literal
from pydantic import BaseModel, Field

class ViTConfig(BaseModel):
    image_size: int = Field(224, ge=32, le=1024, json_schema_extra={"ui_group": "Data"})
    epochs: int = Field(10, ge=1, json_schema_extra={"ui_group": "Optimization"})
    learning_rate: float = Field(3e-4, gt=0, json_schema_extra={"ui_group": "Optimization"})
    variant: Literal["vit_b_16", "vit_l_16"] = Field("vit_b_16", json_schema_extra={"ui_group": "Model"})
    seed: int = 42
```
Supported in forms: numbers with bounds, enums (`Literal`), booleans, strings, nested models (collapsible
sections), optional fields, lists of strings. `title`/`description` become labels/help text.

## 2. Adapter (light module — no torch import at module level)

```python
import importlib.util
from app.ml.contracts import (Availability, DatasetRequirements, ExportFormat, ModelAdapter, ModelFamily,
                              ModelInfo, OutputSpec, TensorSpec, TrainingCapabilities)
from app.ml.registry import register_model

@register_model
class ViTAdapter(ModelAdapter):
    info = ModelInfo(
        family=ModelFamily.CLASSIFICATION, name="vit", display_name="Vision Transformer", framework="pytorch",
        export_formats=[ExportFormat.ONNX.value],
        dataset_requirements=DatasetRequirements(task=ModelFamily.CLASSIFICATION, min_images=20, min_classes=2),
        capabilities=TrainingCapabilities(supports_pretrained=True, estimated_vram_mb=6000),
        evaluation_metrics=["accuracy", "f1"],
        input_spec=TensorSpec(name="images", shape=["batch", 3, "H", "W"]),
        output_spec=[OutputSpec(name="logits", kind="logits")],
    )
    config_model = ViTConfig

    @classmethod
    def availability(cls) -> Availability:          # capability discovery
        ok = importlib.util.find_spec("torchvision") is not None
        return Availability(available=ok, reason=None if ok else "torchvision missing")

    def create_trainer(self, config):
        from my_plugin.vit_trainer import ViTTrainer  # heavy import here
        return ViTTrainer(config)

    def create_evaluator(self, config):              # optional
        from my_plugin.vit_trainer import ViTEvaluator
        return ViTEvaluator(config)

    def build_export_spec(self, checkpoint_path, model_meta, config):  # enables generic exporters
        from my_plugin.vit_trainer import export_spec
        return export_spec(checkpoint_path)
```

Optional hooks: `validate_dataset()` (extra dataset checks), `custom_exporters()` (framework-native export, e.g.
Anomalib), `supported_export_formats()` (runtime capability checks), `estimate_vram_mb()` (GPU scheduling).

## 3. Trainer contract

```python
from app.ml.contracts import Trainer, TrainContext, TrainOutcome

class ViTTrainer(Trainer):
    def fit(self, ctx: TrainContext) -> TrainOutcome:
        # ctx.dataset: DatasetSnapshot (local image/mask paths, splits, labels)
        # ctx.workspace: checkpoints_dir / logs_dir / data_dir / artifacts_dir (persisted by the platform)
        # ctx.device: "cpu" | "cuda:N" (already leased for you)
        # ctx.reporter: log(), metrics(values, epoch=, phase=), progress(...), checkpoint(path), check_cancelled()
        for epoch in range(1, cfg.epochs + 1):
            for batch in loader:
                ctx.reporter.check_cancelled()        # cooperative cancellation (call often)
                ...
            ctx.reporter.metrics({"train_loss": ..., "val_accuracy": ...}, epoch=epoch, phase="epoch")
        return TrainOutcome(checkpoint_path=best, metrics=best_metrics, model_meta={"classes": ...})
```
Free GPU memory in a `finally:` block. Never write outside `ctx.workspace`.

## 4. ExportSpec → manifest
Return the eval-mode `nn.Module`, an example input, `TensorSpec`/`OutputSpec`s, `PreprocessingSpec` (resize,
normalization) and `PostprocessingSpec` (`softmax`, `sigmoid`, `anomaly`, `segmentation_argmax`, …). Output `kind`s
tell the runtime what each tensor means — see [export-package.md](export-package.md).

## 5. Register
- **Inside this repo**: put the module under `app/ml/...` and add it to `BUILTIN_PLUGIN_MODULES`, or
- **Environment**: `PLUGIN_MODULES='["my_plugin.vit"]'`, or
- **Installable package** (no repo change):
  ```toml
  [project.entry-points."vision_platform.models"]
  vit = "my_plugin.vit:ViTAdapter"
  ```
  and install it into the worker image (and API image if its module imports nothing heavy).

Verify with `GET /api/v1/models/registry/classification/vit` and the test pattern in
`backend/tests/ml/test_registry.py` (registration without core changes; plugin import without torch).
