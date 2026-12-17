# Exported model package — contract between backend exporters and `vision-runtime`

An export is a directory (or a `.zip` of that directory, files at the archive root or inside one top folder):

```
model_export/
  manifest.json        # validated against shared/schemas/model-manifest.schema.json (manifest_version "1.x")
  model.onnx           # or model.pt (TorchScript) / model_state_dict.pt — name given by manifest.model_file
  metadata.json        # optional, informational (training config, metrics)
```

## Input convention (all tasks)
- `input.shape` = `[N, C, H, W]` (`layout: NCHW`), `N` may be a string (`"batch"`) when `dynamic_batch: true`;
  if N is the integer 1 and `dynamic_batch` is false, the runtime must run batches one image at a time.
- Preprocessing order: decode → convert to `input.color_space` (RGB default) → resize to `preprocessing.resize`
  (`[H, W]`, mode `stretch` = plain resize, `interpolation` bilinear default) → float32 → multiply by `scale`
  (default 1/255) → if `normalization` not null: `(x - mean) / std` per channel → HWC→CHW → stack batch.
- `input.dtype` `float32` (uint8 means skip scale/normalization).

## Outputs and postprocessing (per task)
`outputs[].kind` tells the runtime what each named ONNX/TorchScript output means. Output order in TorchScript
(tuple) equals the order of `outputs`.

### classification
- outputs: one `logits` (`[N, C]`) — or `probabilities` (already normalized, postprocessing `identity`).
- `postprocessing.type`: `softmax` (single-label) | `sigmoid` (multi-label; `threshold`, default 0.5) | `identity`.
- `classes`: index → name. Result: predictions sorted by confidence (`top_k` optional, default all for multi-label
  above threshold / top-1..k for single-label).

### anomaly
- outputs (any subset, at least `anomaly_score` or `anomaly_map`):
  `anomaly_score` `[N]` or `[N,1]`, `anomaly_map` `[N,1,H,W]` or `[N,H,W]`, `anomaly_label` `[N]` (bool/int), `anomaly_mask` `[N,1,H,W]`/`[N,H,W]` (bool/int).
- `postprocessing.type = "anomaly"`, `threshold` = image-level threshold on the *normalized* score (default 0.5).
  `params`:
  - `normalization`: `{"method":"none"}` (outputs already in [0,1], e.g. Anomalib exports) or
    `{"method":"min_max","score_min":a,"score_max":b,"map_min":c,"map_max":d}` → `clip((x - min)/(max - min), 0, 1)`
    applied to score and map respectively (if map_* missing, use score_*).
  - `pixel_threshold` (normalized, default = `threshold`) → predicted mask = normalized map ≥ pixel_threshold.
  - `score_from_map`: if true and no `anomaly_score` output → score = max of the (raw) map.
- Result: `anomaly_score` (normalized float), `is_anomalous` (score ≥ threshold), `anomaly_map` (float32 HxW in [0,1],
  resized to the original image size, bilinear), `predicted_mask` (bool HxW at original size), `raw_score`.

### segmentation
- outputs: `segmentation_logits` `[N, C, H, W]` or `segmentation_mask` `[N, H, W]` (int).
- `postprocessing.type`: `segmentation_argmax` (C > 1) | `segmentation_sigmoid` (C == 1, `threshold` default 0.5).
- `classes`: index = pixel value (0 usually background).
- Result: `mask` (int32 HxW at original size, nearest), `scores` (per-class max/mean probability), `classes`.

## Formats
| export_format | runtime.backend | loader |
|---|---|---|
| `onnx` | `onnxruntime` | onnxruntime.InferenceSession (providers CUDA → CPU per `device`) |
| `torchscript` | `pytorch` | `torch.jit.load` |
| `pytorch_state_dict` | `pytorch` | needs an architecture builder: `extra.builder` + `extra.architecture_kwargs`; runtime supports `builder: "classification"` with torchvision architectures (`resnet18`, `resnet50`, `efficientnet_b0`, `mobilenet_v3_small`, `mobilenet_v3_large`); otherwise raise a clear error recommending ONNX/TorchScript |

## Backend-side examples (what the platform writes)
Classification (`resnet18`): input `images` `["batch",3,224,224]`, ImageNet normalization, output `logits` kind `logits`, postprocessing `softmax`.
Anomaly built-in `feature_gaussian`: input `images` `["batch",3,256,256]` ImageNet normalization, outputs
`anomaly_map` (`[N,1,256,256]`, raw distance) and `anomaly_score` (`[N]`, raw max), postprocessing `anomaly` with
`min_max` normalization computed on validation data and `threshold` chosen by best F1 (or 0.5 if no anomalous validation images).
Anomaly Anomalib export: input `input` raw `[1,3,H,W]` scaled to [0,1] with `normalization: null`; outputs named as Anomalib
exports them (`pred_score`, `pred_label`, `anomaly_map`, `pred_mask`) mapped to kinds; `normalization.method = "none"`, threshold 0.5.
Segmentation (`unet`/`deeplabv3`): output `logits` kind `segmentation_logits`, postprocessing `segmentation_argmax`.
