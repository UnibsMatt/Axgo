# vision-runtime — architecture

`vision-runtime` (in `runtime/`) is the standalone inference SDK. It depends only on the export package contract (see [export-package.md](export-package.md) and `shared/schemas/model-manifest.schema.json`), never on backend code. For installation and usage, see [runtime/README.md](../runtime/README.md).

## Pipeline

```
VisionModel.load(path)
  └─ loader.open_package         directory | manifest.json | .zip (safe extraction: no traversal/absolute/symlinks)
       └─ manifest.parse_manifest   manual validation mirroring the JSON schema (+ jsonschema if installed)
  └─ backends.select_backend     explicit backend → manifest.runtime.backend → any installed backend for the format
       └─ RuntimeBackend.load       ONNXRuntimeBackend (providers from device) | PyTorchBackend (TorchScript / state_dict)
  └─ postprocessing.get_postprocessor(manifest.postprocessing.type)

VisionModel.predict(image)
  └─ preprocessing.preprocess_image   to RGB → resize (stretch|letterbox|center_crop) → scale → normalize → layout
  └─ backend.run({input.name: batch}) → {output name: ndarray}
  └─ tasks.split_batch                per-sample dict keyed by output *kind* (logits, anomaly_map, ...)
  └─ postprocessor(outputs, manifest, geometry, options) → PredictionResult
```

- **Geometry**: preprocessing records how the original image maps into the model input. Dense outputs (anomaly maps, masks, segmentation) are mapped back to the original resolution with `resize_to_original`. For letterbox this means un-padding, and for center-crop it means placing the map back into the cropped region.
- **Batching**: models with a dynamic batch dimension run in chunks (`batch_size`, default all at once). Static-batch models (for example Anomalib exports with batch 1) run one fixed-size batch at a time, with the last batch padded.
- **Devices**:
  - `auto` picks CUDA when ONNX Runtime has `CUDAExecutionProvider`, otherwise CPU.
  - An explicit `cuda` request without the provider raises `BackendUnavailableError`, which suggests installing `vision-runtime[onnx-gpu]`.
  - The runtime also checks the providers the session actually got, because ONNX Runtime silently falls back to CPU when the CUDA libraries are missing.

## Module map

| module | role |
|---|---|
| `manifest.py` | `Manifest` dataclasses, `validate_manifest_dict`, `parse_manifest`, `load_manifest`, `bundled_schema` |
| `loader.py` | `open_package`, `extract_zip`, `ModelPackage` |
| `backends/` | `RuntimeBackend` ABC, `ONNXRuntimeBackend`, `PyTorchBackend`, `register_backend`, `select_backend`, `register_builder` |
| `preprocessing/` | input normalization (path/PIL/NumPy, RGB/BGR, gray/RGBA/16-bit), `preprocess_image`, `resize_to_original` |
| `postprocessing/` | postprocessor registry + math (`softmax`, `sigmoid`, `min_max_normalize`, `anomaly_normalizers`) |
| `tasks/` | built-in postprocessors: `softmax`/`sigmoid`/`identity`, `anomaly`, `segmentation_argmax`/`segmentation_sigmoid` |
| `results.py` | `PredictionResult`, `ClassificationResult`, `AnomalyResult`, `SegmentationResult` |
| `visualization/` | heatmaps and overlays (NumPy + Pillow) |
| `cli.py` | `vision-runtime predict/info` |

## Extending

**New postprocessing type.** Register a function under the manifest's `postprocessing.type`:

```python
from vision_runtime.postprocessing import register_postprocessor
from vision_runtime.results import PredictionResult

@register_postprocessor("my_type")
def my_post(outputs, manifest, geometry, options) -> PredictionResult:
    logits = outputs["logits"]        # per-sample arrays keyed by output kind
    ...
```

**New backend.** Subclass `RuntimeBackend`: set `name` and `formats`, then implement `available`, `load`, `run`, `input_names` and `output_names`. Pass the class to `vision_runtime.backends.register_backend`. Selection picks it up whenever a manifest's `export_format` matches.

**State-dict architectures.** `register_builder("<extra.builder>", fn(manifest) -> torch.nn.Module)`. The built-in `classification` builder rebuilds torchvision classifiers with the platform's head replacement. If `extra.architecture_kwargs.dropout > 0`, the head is `Sequential(Dropout, Linear)`.

## Requirements on exporters (backend side)
1. ONNX input and output names must match `input.name` and `outputs[].name`. This is checked at load time.
2. The output `kind` decides the meaning; output order only matters for TorchScript tuples.
3. Anomaly exports need either `postprocessing.params.normalization` (`min_max` with `score_min`/`score_max` and optional `map_min`/`map_max`) or `{"method":"none"}` when the outputs are already in `[0, 1]`. `threshold` is expressed in normalized space.
4. If an export contains `anomaly_label` or `anomaly_mask` outputs, they are authoritative unless the caller overrides `threshold`/`pixel_threshold`.
5. Integer `input.shape[0]` with `dynamic_batch` absent or false means a static batch. A string batch dimension means a dynamic batch.
6. **TorchScript availability:** recent PyTorch builds (such as 2.16 in the dev venv) no longer ship `torch.jit.trace/script/load`. The runtime raises a clear `UnsupportedModelError` in that case, and exporters should check `hasattr(torch.jit, "trace")` before offering the `torchscript` format.
