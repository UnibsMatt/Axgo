# vision-runtime

Lightweight inference runtime for models trained and exported by the **Vision Platform**.
Load an exported model package and get standardized predictions. You don't need the backend, the dashboard or any training dependencies.

- Supported tasks: **classification** (single- and multi-label), **anomaly detection** (image score, anomaly map, predicted mask) and **semantic segmentation**.
- Formats: **ONNX** (ONNX Runtime, CPU or CUDA) and **TorchScript / PyTorch state_dict** (PyTorch backend).
- Manifest-driven: resize, normalization, color space, output mapping and thresholds all come from `manifest.json`.
- Core dependencies are only `numpy` and `pillow`.

## Installation

```bash
pip install dist/vision_runtime-0.1.0-py3-none-any.whl            # core only (no backend)
pip install "dist/vision_runtime-0.1.0-py3-none-any.whl[onnx]"     # + ONNX Runtime (CPU)
```

| extra | installs | use for |
|---|---|---|
| `onnx` | `onnxruntime` | ONNX models on CPU (recommended default) |
| `onnx-gpu` | `onnxruntime-gpu` | ONNX models on NVIDIA GPUs (needs a compatible CUDA/cuDNN) |
| `pytorch` | `torch` | TorchScript exports |
| `pytorch-state-dict` | `torch`, `torchvision` | `pytorch_state_dict` exports of torchvision classifiers |
| `opencv` | `opencv-python-headless` | convenience only; OpenCV arrays work without it |
| `validation` | `jsonschema` | extra manifest validation against the bundled JSON schema |
| `visualization` | (nothing) | overlays use NumPy + Pillow; kept for forward compatibility |

Install only one of `onnx` and `onnx-gpu`, because they provide the same Python module.

Build the wheel from the repository root:

```bash
scripts/build_runtime.sh            # or: python -m build runtime
```

## Quickstart

```python
from vision_runtime import VisionModel

model = VisionModel.load("./model_export")       # directory, manifest.json, or .zip bundle
result = model.predict("./image.jpg")
print(result)
```

```python
result = model.predict(image="./image.jpg", device="auto")
```

```python
results = model.predict_batch(images=["image1.jpg", "image2.jpg"])
```

### Inputs
`predict` accepts any of the following:
- a path (`str` / `Path`);
- a `PIL.Image`;
- a NumPy array (`HxW`, `HxWx1`, `HxWx3` or `HxWx4`; `uint8`, or float in `[0, 1]`).

Arrays are assumed to be RGB. For OpenCV images, pass `color_order="BGR"`:

```python
import cv2
frame = cv2.imread("part.png")
result = model.predict(frame, color_order="BGR")
```

### Per-call options
You can override these options per call: `threshold` (anomaly image threshold, or multi-label/binary-segmentation threshold), `pixel_threshold` (anomaly mask) and `top_k` (classification).

```python
result = model.predict("part.png", threshold=0.7)
```

## Results

All results derive from `PredictionResult` (`task`, `image_size`) and offer `to_dict(include_arrays=False)`.
Arrays stay NumPy arrays; `to_dict` summarizes them unless `include_arrays=True`.

**ClassificationResult**
- `predictions`: a list of `ClassPrediction(class_id, class_name, confidence)`, sorted by confidence.
- `label`, `class_id`, `confidence`: the top-1 prediction.
- `scores`: the full probability vector.
- `multi_label`: for multi-label models, `predictions` contains every class at or above the threshold.

```python
{"task": "classification", "predictions": [{"class_id": 0, "class_name": "normal", "confidence": 0.98}]}
```

**AnomalyResult**
- `anomaly_score`: normalized to `[0, 1]`.
- `is_anomalous`, `threshold`, `raw_score`.
- `anomaly_map`: `float32`, `HxW` at the original image size, values in `[0, 1]`.
- `predicted_mask`: `bool`, `HxW`.

**SegmentationResult**
- `mask`: `int32`, `HxW` at the original size; each pixel value is a class index.
- `classes`, `scores` (per-class mean probability) and `present_classes`.

## Devices and providers

```python
VisionModel.load(path, device="auto")    # CUDA if available, else CPU
VisionModel.load(path, device="cpu")
VisionModel.load(path, device="cuda:0")  # BackendUnavailableError if no CUDA provider (install [onnx-gpu])
VisionModel.load(path, providers=["CPUExecutionProvider"])   # explicit ONNX Runtime providers
VisionModel.load(path, backend="pytorch")                    # force a backend
model.to("cpu")                                              # move a loaded model
model.warmup()                                               # or VisionModel.load(..., warmup=True)
```

`model.metadata`, `model.class_names`, `model.input_spec` and `model.manifest` expose model information.

### Errors
All runtime errors derive from `VisionRuntimeError`:
- `ManifestError`
- `ModelLoadError`
- `BackendUnavailableError`, which names the pip extra to install
- `InputError`
- `UnsupportedModelError`

## Visualization

```python
from vision_runtime import visualization as viz

viz.overlay_anomaly("part.png", result).save("overlay.png")       # heatmap + mask contour + label
viz.anomaly_heatmap(result.anomaly_map)                           # PIL image
viz.overlay_mask("part.png", result.predicted_mask)
viz.overlay_segmentation("scene.png", seg_result)
viz.draw_classification_label("cat.jpg", cls_result, top_k=3)
```

## CLI

```bash
vision-runtime predict ./model_export img1.jpg img2.jpg --device cpu --json
vision-runtime predict ./model.zip part.png --threshold 0.6 --save-overlay ./viz
vision-runtime info ./model_export
```

## Model package

A model package is a directory, or a `.zip` of one, containing `manifest.json` and the model file.
The manifest's version is `1.x` and it is validated against the bundled `vision_runtime/schemas/model-manifest.schema.json`.
See `docs/export-package.md` and `docs/runtime.md` in the platform repository.
