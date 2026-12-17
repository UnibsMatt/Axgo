# REST API contract — `/api/v1`

Authoritative contract between the FastAPI backend and the React dashboard. OpenAPI is served live at
`/docs` and `/openapi.json`; this document is the human-readable spec both sides build against.

## Conventions
- JSON everywhere; IDs are strings (32-char hex UUIDs); timestamps are ISO-8601 UTC strings.
- Optional auth: if `API_KEY` is configured, send header `X-API-Key: <key>` (SSE / file URLs: `?api_key=<key>`).
- Errors: HTTP 4xx/5xx with body `{"error": {"code": "not_found", "message": "...", "details": <any|null>}}`.
  Codes: `not_found` 404, `conflict` 409, `validation_failed` 422 (details = list of pydantic errors or issues),
  `unsupported` 400, `security_violation` 400, `payload_too_large` 413, `dependency_unavailable` 503.
- Paginated lists: `{"items": [...], "total": 123, "offset": 0, "limit": 50}`.
- `task_type` / `family` ∈ `classification | anomaly | segmentation`.

## Health & hardware
`GET /health` → `{"status":"ok","version":"0.1.0","database":"ok|error","redis":"ok|unavailable|disabled","queue":"celery|inline"}`

`GET /hardware` →
```json
{
  "api": HardwareInfo,
  "workers": [WorkerInfo],
  "summary": {"gpu_available": true, "gpu_count": 1, "device_options": ["auto","cpu","cuda:0"],
              "message": "1 GPU available on worker vp-worker-1 (NVIDIA GeForce RTX 3070)"}
}
```
`HardwareInfo`:
```json
{"hostname":"...","os":"Linux 6.6","platform":"...","python_version":"3.11.9",
 "cpu":{"model":"...","physical_cores":8,"logical_cores":16},
 "memory":{"total_bytes":34359738368},
 "torch":{"installed":true,"version":"2.5.1","cuda_available":true,"cuda_version":"12.4","cudnn_version":"90100"},
 "gpus":[GpuInfo],
 "onnxruntime":{"installed":true,"version":"1.20.0","providers":["CUDAExecutionProvider","CPUExecutionProvider"]}}
```
`GpuInfo`: `{"index":0,"name":"NVIDIA GeForce RTX 3070","memory_total_mb":8192,"memory_used_mb":512,"memory_free_mb":7680,"utilization_percent":12|null,"compute_capability":"8.6","temperature_c":45|null}`

`WorkerInfo`: `{"name":"celery@host","hostname":"host","last_seen":"...","status":"online|stale","concurrency":1,"active_jobs":["<job id>"],"hardware":HardwareInfo,"plugins":{"classification/resnet18":{"available":true,"reason":null}}}`

## Monitoring
- `GET /monitoring/overview` → `{"projects":3,"datasets":5,"images":1200,"models":4,"exports":6,"jobs":{"total":10,"queued":0,"pending":0,"running":1,"completed":7,"failed":1,"cancelled":1}}`
- `GET /monitoring/system` → `{"timestamp":"...","cpu_percent":12.5,"memory":{"total_bytes":0,"used_bytes":0,"percent":40.1},"disk":{"total_bytes":0,"used_bytes":0,"free_bytes":0,"percent":55.0},"storage":{"backend":"local","root":"/data/storage","used_bytes":123456},"queue":{"backend":"celery","length":0,"active":1},"workers_online":1}`
- `GET /monitoring/gpu` → `{"timestamp":"...","gpus":[{"worker":"celery@host","index":0,"name":"...","utilization_percent":87,"memory_used_mb":5100,"memory_total_mb":8192,"temperature_c":70}]}` (empty list on CPU-only systems)

## Projects & classes
- `GET /projects` → `[Project]`; `POST /projects` body `{"name","description"?,"task_type","multi_label"?:false,"metadata"?:{}}` → `Project` (201)
- `GET|PATCH|DELETE /projects/{id}` (PATCH: name, description, multi_label, metadata; DELETE removes datasets/models/artifacts)
- `Project`: `{"id","name","description","task_type","multi_label","metadata":{},"created_at","updated_at","stats":{"datasets":1,"images":100,"annotated":80,"classes":3,"jobs":2,"models":1}}`
- `GET /projects/{id}/classes` → `[LabelClass]`; `POST /projects/{id}/classes` `{"name","color"?,"description"?}` → `LabelClass`
- `PATCH /classes/{id}` `{"name"?,"color"?,"description"?}`; `DELETE /classes/{id}` (also removes the label from annotations)
- `LabelClass`: `{"id","project_id","name","color":"#22c55e","index":0,"description":""}`
  For anomaly projects classes are used as **defect categories**; for segmentation `index` is the mask pixel value (0 = background is created automatically).

## Datasets
- `GET /datasets?project_id=` → `[Dataset]`; `POST /datasets` `{"project_id","name","description"?}`; `GET|PATCH|DELETE /datasets/{id}`
- `Dataset`: `{"id","project_id","name","description","created_at","item_count":100,"stats":DatasetStats,"latest_version":DatasetVersion|null}`
- `POST /datasets/{id}/upload` — multipart: `files` (repeatable; images and/or `.zip`). The filename may contain a relative path
  (folder uploads send `webkitRelativePath`, e.g. `cats/img1.jpg`). Optional form fields:
  `import_format` = `auto|images|imagefolder|anomalib_folder|segmentation_pairs` (default `auto`), `split` = `train|val|test|unassigned`.
  `auto`: classification → ImageFolder if images sit in sub-folders (folder name = class, created if missing);
  anomaly → Anomalib folder conventions (`good/`/`normal/` → normal, other folders → anomalous with defect category,
  `ground_truth/<cat>/<stem>_mask.png` → masks); segmentation → `images/` + `masks/` pairs by stem.
  → `{"added":10,"duplicates":2,"skipped":[{"name":"x.txt","reason":"not an image"}],"labels_created":["cat"],"annotations_imported":8}`
- `GET /datasets/{id}/images?offset=0&limit=60&split=&class_id=&status=annotated|unannotated|partial&anomaly_label=normal|anomalous|none&search=` → `Page[DatasetItem]`
- `DatasetItem`: `{"id","dataset_id","original_name","width","height","size_bytes","split":"train|val|test|unassigned","created_at","image_url":"/api/v1/datasets/{d}/images/{i}/file","thumbnail_url":"/api/v1/datasets/{d}/images/{i}/thumbnail","annotation":Annotation|null}`
- `GET /datasets/{id}/images/{item_id}/file` and `/thumbnail` → image bytes
- `DELETE /datasets/{id}/images/{item_id}`; `POST /datasets/{id}/images/delete` `{"item_ids":[...]}` → `{"deleted":n}`
- `GET /datasets/{id}/stats` → `DatasetStats`:
  `{"total","annotated","unannotated","per_split":{"train","val","test","unassigned"},"per_class":{"cat":10},"per_anomaly_label":{"normal":50,"anomalous":5},"per_defect_category":{"scratch":3},"with_masks":5,"image_size":{"min_width","max_width","min_height","max_height"}}`
- `POST /datasets/{id}/splits` `{"train":0.7,"val":0.2,"test":0.1,"seed":42,"only_unassigned":false,"stratify":true}` → `DatasetStats`
  (anomaly datasets: anomalous images never go to `train`.)
- `POST /datasets/{id}/items/split` `{"item_ids":[...],"split":"test"}` → `{"updated":n}`
- `GET /datasets/{id}/versions` → `[DatasetVersion]`; `POST /datasets/{id}/versions` `{"note"?:""}` → `DatasetVersion` (immutable snapshot)
- `DatasetVersion`: `{"id","dataset_id","version":3,"note","item_count","stats":DatasetStats,"created_at"}`
- `GET /datasets/{id}/export?format=imagefolder|anomalib_folder|segmentation_pairs|manifest&version_id=` → ZIP download

## Annotations
- `Annotation`: `{"id","item_id","dataset_id","status":"unannotated|annotated|partial","labels":["<class id>"],"anomaly_label":"normal|anomalous|null","defect_category":"<class id>|null","has_mask":false,"mask_url":"/api/v1/annotations/{item}/mask?rev=2"|null,"mask_revision":2,"updated_at"}`
- `GET /annotations?dataset_id=&item_ids=a,b` → `[Annotation]`
- `POST /annotations` (upsert by item) `{"item_id","labels"?,"anomaly_label"?,"defect_category"?,"status"?}` → `Annotation`
  Status is derived when omitted: classification → `annotated` iff labels non-empty; anomaly → `annotated` iff anomaly_label set
  (anomalous without mask stays `annotated`; the UI may set `partial` explicitly). Single-label projects keep only one label.
- `POST /annotations/bulk` `{"item_ids":[...],"labels"?:[...],"mode":"set|add|remove","anomaly_label"?,"status"?}` → `{"updated":n}`
- `PUT /annotations/{item_id}/mask` multipart `file` = PNG (anomaly: white(>127)=defect; segmentation: pixel = class index), same size as the image → `Annotation`
- `GET /annotations/{item_id}/mask` → PNG; `DELETE /annotations/{item_id}/mask`; `DELETE /annotations/{item_id}` (reset)

## Model plugins (architectures)
- `GET /models/registry?family=` → `[ModelDescriptor]`; `GET /models/registry/{family}/{name}` → `ModelDescriptor`
- `ModelDescriptor`:
```json
{"key":"classification/resnet18","family":"classification","name":"resnet18","display_name":"ResNet-18","framework":"pytorch",
 "description":"...","tasks":[...],"tags":[...],"export_formats":["onnx","torchscript","pytorch_state_dict"],"default_export_format":"onnx",
 "dataset_requirements":{"task":"classification","min_images":4,"min_images_per_class":5,"min_classes":2,"requires_masks":false,"supports_masks":false,"requires_normal_images":false,"supports_multi_label":true,"notes":""},
 "capabilities":{"supports_cpu":true,"supports_gpu":true,"epoch_based":true,"supports_early_stopping":true,"supports_pretrained":true,"supports_mixed_precision":true,"supports_cancellation":true,"estimated_vram_mb":2048,"cpu_feasible":true,"notes":""},
 "evaluation_metrics":["accuracy",...],"input_spec":{...},"output_spec":[...],
 "availability":{"available":true,"reason":null},
 "config_schema": <JSON Schema (pydantic v2): may use $defs/$ref, enum, minimum/maximum, exclusiveMinimum, title, description, default; properties may carry "ui_group">,
 "default_config": {...}}
```
  The dashboard must render training forms **only** from `config_schema` (no per-model code).

## Training jobs
- `TrainingRequest`: `{"project_id","dataset_version_id","family","architecture","name"?,"params":{},"hardware":{"device":"auto|cpu|cuda:0"},"export_formats":["onnx"]}`
- `POST /training/validate` TrainingRequest → `{"valid":true,"issues":[{"severity":"error|warning","message","code"}],"params":{normalized},"device":{"requested":"auto","resolved_hint":"cuda:0|cpu","message":"..."}}`
- `POST /training/jobs` TrainingRequest → `Job` (201). 422 if invalid.
- `GET /training/jobs?project_id=&status=&kind=train|export&limit=100` → `[Job]` (newest first)
- `Job`:
```json
{"id","project_id","kind":"train|export","status":"queued|pending|running|completed|failed|cancelled","family","architecture","name",
 "dataset_version_id","config":{"params":{},"hardware":{},"export_formats":[]},"device":"cuda:0|cpu|null","worker":"...|null",
 "progress":{"epoch":3,"total_epochs":20,"step":10,"total_steps":40,"percent":12.5,"message":"..."},
 "latest_metrics":{"train_loss":0.4,"val_accuracy":0.9},"error":null,"cancel_requested":false,"retry_of":null,"model_id":"...|null",
 "created_at","started_at","finished_at","duration_s":12.3,"resources":{"gpu_mem_peak_mb":1200}}
```
- `GET /training/jobs/{id}`; `POST /training/jobs/{id}/cancel?force=false` → `Job`; `POST /training/jobs/{id}/retry` → new `Job`; `DELETE /training/jobs/{id}` (finished jobs only)
- `GET /training/jobs/{id}/logs?offset=0` → `{"lines":["..."],"next_offset":120}`
- `GET /training/jobs/{id}/metrics` → `{"history":[{"epoch":1,"step":null,"phase":"epoch","values":{"train_loss":0.7,"val_loss":0.6},"timestamp":"..."}]}`
- `GET /training/jobs/{id}/checkpoints` → `[{"name":"best.pt","size_bytes":123,"epoch":4,"metadata":{},"created_at":"..."}]`

## Trained models (versions)
- `GET /models?project_id=&family=&status=` → `[ModelVersion]`
- `ModelVersion`:
```json
{"id","project_id","job_id","name","family","architecture","framework","version":2,"dataset_version_id",
 "config":{...},"metrics":{...},"evaluation":{"split":"test","metrics":{...},"details":{...},"num_samples":20}|null,
 "status":"staged|production|archived","model_meta":{...},"created_at","artifact_prefix":"projects/.../v2",
 "supported_export_formats":["onnx","torchscript","pytorch_state_dict"],"exports":[ModelExport]}
```
- `GET /models/{id}`; `PATCH /models/{id}` `{"name"?,"status"?}`; `DELETE /models/{id}`; `POST /models/{id}/promote` → production (others → staged)
- `GET /models/compare?ids=a,b,c` → `{"models":[ModelVersion],"metric_keys":["accuracy","f1",...]}`
- `POST /models/{id}/export` `{"format":"onnx","options"?:{}}` → `ModelExport` (runs as job kind `export`)
- `GET /models/{id}/exports` → `[ModelExport]`; `GET /exports/{id}`; `GET /exports/{id}/download` → ZIP (manifest.json + model file)
- `ModelExport`: `{"id","model_id","format","status":"pending|running|completed|failed","job_id","manifest":{...}|null,"validation":{"checks":[{"name","passed","message"}],"max_abs_diff":1e-6}|null,"error":null,"created_at","download_url":"/api/v1/exports/{id}/download"|null,"files":[{"name","size_bytes"}]}`
- `GET /models/{id}/artifacts` → `[{"key","name","size_bytes","download_url"}]`; `GET /models/{id}/artifacts/download?key=` → file

## Server-Sent Events
`GET /events?job_id=<optional>&topics=jobs,exports` (`text/event-stream`). Each message: `event: <type>` + `data: <json>`.
| type | data |
|---|---|
| `job.status` | full `Job` |
| `job.progress` | `{"job_id","progress":{...}}` |
| `job.metrics` | `{"job_id","epoch","step","phase","values":{...},"timestamp"}` |
| `job.log` | `{"job_id","line","level","timestamp"}` |
| `job.checkpoint` | `{"job_id","name","epoch","metadata"}` |
| `export.status` | full `ModelExport` |
| `heartbeat` | `{"timestamp"}` every 15 s |
