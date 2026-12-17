# Requirements — Modular Computer Vision AI Platform

Original brief, condensed without dropping requirements. Source of truth for scope.

## Goal
Modular, extensible, Docker-based platform to manage CV datasets, annotations, training, evaluation,
export and inference deployment. Model families: **Anomaly detection/segmentation (Anomalib)**,
**Image classification (PyTorch)**, **Image segmentation (PyTorch)**. New architectures/frameworks/families/
export formats must be addable **without modifying the core** (implement adapter + register).

Initial priorities: classification annotation+training, anomaly annotation+training, evaluation+export,
GPU-aware training, ONNX as standard deployment format, Python runtime `.whl`.

Principles: clean architecture, SOLID, interfaces, DI, separation of concerns, type hints, Pydantic,
structured logging, tests, migrations, API versioning, reproducible configs, versioned artifacts,
no hardcoded model-specific frontend logic. API must not contain training logic; training must not
depend on FastAPI; no large models in the FastAPI process; background workers; multiple queued jobs;
GPU resource awareness; secure uploads / archive extraction / artifact access.
Do NOT generate empty placeholder files. Unimplemented features must be clearly marked "planned".
Prioritize working end-to-end workflows (backend + usable frontend for each feature).

## A. Dashboard (React, Vite, TS, Tailwind, React Router, TanStack Query, Zustand, Recharts)
- **A1 Overview**: totals for projects, datasets, jobs (running/completed/failed), models; GPU util + VRAM; CPU/RAM; storage.
- **A2 Projects**: create, type (classification/anomaly/segmentation), metadata, datasets, labels/classes, training history, model versions.
- **A3 Datasets**: image / folder / ZIP upload, import, organization, preview, statistics, train/val/test splits, versioning. Generic dataset abstraction for multiple annotation formats.
- **A4 Classification annotation**: gallery, preview, assign one or many classes (per project config), CRUD classes, bulk labeling, filter by class and annotated/unannotated, progress, stats, keyboard shortcuts, autosave. Single-label first; schema supports multi-label.
- **A5 Anomaly annotation** (industrial inspection style): gallery, inspection, normal/anomalous, pixel masks, brush, eraser, polygon, brush size, zoom/pan, mask overlay, toggle image/mask, save/edit; statuses unannotated/normal/anomalous/partially annotated. Concepts: normal imgs, anomalous imgs, GT masks, defect categories, train/test splits. Anomalib conventions with generic internal representation.
- **A6 Training wizard**: project → dataset+version → family → architecture → params → hardware → review → start. Classification params: arch, image size, batch, epochs, LR, optimizer, loss, augmentation, split, early stopping, checkpoints. Anomaly: Anomalib model, dataset config, image size, batch, normalization, preprocessing, model-specific params, threshold. **Forms generated from backend config schemas** (no hardcoded params).
- **A7 Monitoring** (WebSocket/SSE): status, epoch, train/val loss, accuracy, precision, recall, F1, IoU/Dice, anomaly metrics, duration, GPU util/VRAM, logs, checkpoints.
- **A8 Model registry**: name, family, arch, version, dataset version, config, metrics, history, framework, export formats, artifact location, date, status. Compare versions, download, export, delete, promote, evaluation reports.
- **A9 Export center**: generic exporters; ONNX (standard), PyTorch state_dict/checkpoint, TorchScript when supported, Anomalib export formats. Each family declares supported formats. Validate compatibility, input shape/dtype, pre/postprocessing, output schema, dependencies. Every export has a manifest.

## B. Backend (Python 3.11+, FastAPI, Pydantic, SQLAlchemy, Alembic, PostgreSQL, Redis, Celery or pluggable queue, PyTorch, Anomalib, ONNX, Docker)
- **B2 Plugin architecture**: interfaces ModelAdapter, DatasetAdapter, Trainer, Evaluator, Exporter, Predictor, Preprocessor, Postprocessor. Registry (`register(family, name, adapter)`), robust registration (no if/else chains), dynamic discovery. Each adapter exposes metadata, tasks, default config, config validation, dataset requirements, training/eval capabilities, export formats, input/output spec.
- **B3 Training engine**: validate config + dataset, resolve adapter, hardware check, prepare data, train, capture logs/metrics, checkpoints, cancellation, failures, metadata, trigger evaluation, trigger export if requested. Unique job IDs. States: queued, pending, running, completed, failed, cancelled. Isolated worker processes (Celery+Redis, queue abstracted). Submit, status, cancel, retry, history, logs, metrics, resource monitoring. Cancel/failure must work with GPU workloads.
- **B4 Hardware detection** (startup + endpoint): CPU, RAM, OS, Python, PyTorch, CUDA avail/version, GPU name/memory/count/compute capability, ONNX Runtime providers; NVIDIA util/VRAM monitoring. Works CPU-only and GPU. Never assume CUDA. NVIDIA Container Toolkit instructions.
- **B5 Datasets**: local storage, upload, ZIP extraction, validation, metadata, versioning, splitting, annotation persistence, export. Format adapters: classification (ImageFolder, manifest), anomaly (Anomalib-compatible: normal, anomalous, GT masks), segmentation (image/mask pairs, class mappings). Internal representation framework-independent.
- **B6 Anomalib**: adapter layer; models PatchCore, PaDiM, EfficientAD, DRAEM (verify against installed version); dataset prep, train, val, predict, image scores, pixel maps, GT masks, threshold config, eval, export. Capability discovery (export support differs per model).
- **B7 Classification**: custom models, torchvision, transfer learning, pretrained, configurable head/num classes, metrics, checkpoints, ONNX. ResNet18, ResNet50, EfficientNet, MobileNetV3.
- **B8 Segmentation**: semantic seg, image/mask, num classes, image size, augmentation, loss, metrics, checkpoints, ONNX. U-Net and DeepLabV3. UI can come later; backend interfaces from day one.
- **B9 Monitoring**: jobs, workers, CPU, RAM, GPU, VRAM, disk, queue length, training metrics; SSE/WebSocket; persist job metadata + metrics.
- **B10 Storage**: abstract interface; local now, S3/MinIO later. Layout `storage/projects/<p>/{datasets,annotations,runs/<run>/{config.json,metrics.json,logs,checkpoints},models/<family>/<arch>/v<n>/{model.onnx,manifest.json,model_metadata.json}}`. No fixed paths in ML engine.
- **B11 API** (versioned REST, Pydantic, OpenAPI): health, hardware, projects, datasets (+upload, images), annotations, models/registry, models/{id}, training/jobs (+cancel, logs, metrics), models/{id}/export, models/{id}/artifacts, monitoring/system, monitoring/gpu, events.

## C. Runtime SDK `vision-runtime` (.whl, pyproject, `python -m build`)
`VisionModel.load(dir)`, `predict(image, device="auto")`, `predict_batch(images=[...])`. Manifest-driven loader (family, arch, framework, format, input shape/dtype, normalization, pre/post-processing, classes, outputs) — no manual preprocessing. Backends: `RuntimeBackend` → `ONNXRuntimeBackend` (CPU/GPU), `PyTorchBackend`; auto selection; clear errors for missing providers. Results: `PredictionResult`, `ClassificationResult`, `AnomalyResult` (score, is_anomalous, anomaly_map, predicted_mask as arrays), `SegmentationResult`. Inputs: path, NumPy, PIL, OpenCV; batch; CPU/GPU; providers; warm-up; metadata; class names; input validation; consistent exceptions. Optional visualization (labels, heatmaps, mask overlays, seg overlays). Extras: `[onnx]`, `[onnx-gpu]`, `[pytorch]`, `[visualization]`. No training deps.

## 4. Manifest
Versioned schema shared backend↔runtime (`shared/schemas/model-manifest.schema.json`), validated; supports all families; task-specific extensible pre/postprocessing; don't assume softmax.

## 5. Docker
Services frontend, backend, worker, postgres, redis (optional MinIO, monitoring). `docker compose up --build` (CPU) and `-f docker-compose.yml -f docker-compose.gpu.yml` (NVIDIA). Only worker gets GPU. Health checks, depends_on, volumes (db, redis, storage), env-var config, no hardcoded credentials. Dockerfiles: frontend/, backend/, worker/.

## 6. Repo layout
frontend/, backend/, runtime/, shared/schemas/, storage/, docs/ (architecture, api, model-plugin-development, runtime, deployment), scripts/ (check_gpu.py, build_runtime.sh), .env.example, docker-compose*.yml, README.md.

## 8. Roadmap / deliverables per phase
1 Foundation (monorepo, compose, FastAPI, React, PG, Redis, GPU detection, health, registry, manifest) →
2 Dataset & annotation → 3 Training engine (queue, workers, classification, Anomalib, metrics, logs, checkpoints, cancel, GPU monitoring) →
4 Registry & export (evaluation, ONNX, PyTorch, validation, manifest) → 5 Runtime (.whl) → 6 Segmentation expansion (annotation UI, U-Net, DeepLabV3, full workflow).

## 9. Tests
Backend: API, dataset validation, annotation persistence, plugin registration, config validation, job lifecycle, cancellation, hardware detection, artifacts.
ML: classification training, anomaly training, evaluation, export, manifest generation.
Runtime: loading, manifest validation, classification/anomaly/batch prediction, backend selection, CPU, GPU when available.
Frontend: project creation, dataset upload, annotation, training config, monitoring, registry.
Small synthetic datasets + lightweight test models; tests run without GPU.
