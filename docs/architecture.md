# Architecture

```
                ┌──────────────────────────── browser ────────────────────────────┐
                │  React dashboard (Vite, TS, Tailwind, TanStack Query, Zustand)  │
                └───────────────┬──────────────────────────────┬───────────────────┘
                     REST /api/v1 (JSON, multipart)       SSE /api/v1/events
                ┌───────────────▼──────────────────────────────▼───────────────────┐
  frontend ───▶ │ nginx  (static SPA + reverse proxy, unbuffered SSE)              │
                └───────────────┬──────────────────────────────────────────────────┘
                ┌───────────────▼───────────────┐        ┌─────────────────────────┐
  backend       │ FastAPI  (no torch!)          │  SQL   │ PostgreSQL              │
                │ api → services → repositories ├───────▶│ projects, datasets,     │
                │ registry metadata, validation │        │ annotations, jobs,      │
                └───┬───────────────┬───────────┘        │ metrics, models, exports│
                    │ Celery task   │ pub/sub, heartbeats└────────────▲────────────┘
                ┌───▼───────────────▼───┐                             │
                │ Redis (broker, events,│                             │
                │ GPU leases, workers)  │                             │
                └───┬───────────────────┘                             │
                ┌───▼─────────────────────────────────────────────────┴────────────┐
  worker(s)     │ Celery (1 job / process) → JobRunner → TrainingEngine → adapters │
  (GPU here)    │ PyTorch · torchvision · Anomalib · ONNX · ONNX Runtime            │
                └───┬──────────────────────────────────────────────────────────────┘
                    │ artifacts (datasets, runs, checkpoints, exports)
                ┌───▼────────────────────┐        exported package (manifest.json + model)
                │ StorageBackend (local) │ ─────────────────────────────▶ vision-runtime (.whl)
                └────────────────────────┘
```

## Layers (backend/app)

| Layer | Package | Rule |
|---|---|---|
| HTTP | `api/v1/*`, `api/deps.py`, `main.py` | Parse/serialize only. No business logic, no training. |
| Application | `services/*` | Business rules: validation, versioning, job submission, registry. |
| Persistence | `models/` (ORM), `repositories/` | Queries only. Alembic migrations in `alembic/`. |
| Infrastructure | `infrastructure/` (db, hardware, GPU allocator, worker registry), `storage/`, `events/`, `jobs/` | Swappable implementations behind interfaces. |
| Orchestration | `workers/` (runner, reporter, Celery tasks) | Bridges persistence ↔ ML engine. |
| ML engine | `ml/` | **No FastAPI, no DB, no queue.** Receives a snapshot, a workspace and a reporter. |

`core/container.py` is the composition root: it builds the DB, storage, event bus, job queue, worker registry, GPU
allocator and plugin registry from settings. Swapping Celery for another queue = a new `JobQueue` implementation.

## ML engine (backend/app/ml)

- `contracts/` — `ModelAdapter`, `Trainer`, `Evaluator`, `Exporter`, `Predictor`, `DatasetAdapter`,
  `ExportSpec`, `PreprocessingSpec`/`PostprocessingSpec`, `ModelInfo` (metadata, dataset requirements,
  capabilities, export formats, I/O spec), `Reporter` protocol, `TrainContext`, `RunWorkspace`.
- `registry/` — plugin registry with decorator registration and discovery (built-ins, `PLUGIN_MODULES`,
  entry-point group `vision_platform.models`). Broken plugins are reported, never fatal.
- `datasets/snapshot.py` — framework-independent `DatasetSnapshot` (samples with labels / anomaly label / mask).
- `classification/`, `anomaly/`, `segmentation/` — plugins. `plugin.py` files are light (metadata + pydantic config);
  heavy modules (`trainer.py`, `anomalib_impl.py`, …) are imported lazily inside adapter methods.
- `exporters/` — generic ONNX / TorchScript / state_dict exporters driven by `ExportSpec`, manifest building and
  JSON-schema validation. Adapters can override formats (`custom_exporters`, e.g. Anomalib ONNX export).
- `engine.py` — `TrainingEngine.train()` (validate → train → evaluate → write config/metrics) and `.export()`
  (export → validate → manifest → zip bundle).

## Key flows

**Dataset versioning.** Annotations are mutable rows. `POST /datasets/{id}/versions` freezes them into an immutable
JSON snapshot (`shared/schemas/dataset.schema.json`) in storage. Training jobs reference a version id, so a run is
reproducible from `(dataset version, adapter, config, seed)`; the config is stored on the job, the run
(`runs/<job>/config.json`) and the model version. Mask files are revisioned and never overwritten while referenced.

**Training job.** `POST /training/jobs` → `TrainingService.validate` (adapter config schema, dataset requirements,
worker availability, device hints) → `Job(queued)` → `JobQueue.submit`. A Celery worker process runs
`JobRunner.run`: lease a device (`GpuAllocator`, Redis lease + free-VRAM check; if no GPU is free the task is retried
and the job stays `pending`) → `running` → `TrainingEngine.train` with a `DbReporter` (logs to file + SSE, metrics
to `job_metrics`, throttled progress, checkpoints, cooperative cancellation) → register `ModelVersion` (checkpoint
copied under `models/<family>/<arch>/v<n>/`) → optional auto-exports → `completed`.

**Cancellation.** Queued/pending jobs are cancelled immediately (task revoked). Running jobs get
`cancel_requested=true`; `Reporter.check_cancelled()` (called every batch) raises `JobCancelled`, the trainer's
`finally` frees model/optimizer and the CUDA cache, the lease is released and the job is marked `cancelled`.
`?force=true` additionally sends SIGTERM to the worker child; the task converts it to an exception so the job
state is still recorded. Workers run one task per child process (`worker_max_tasks_per_child=1`), so GPU memory is
always returned to the driver. Jobs left `running` by a crashed worker are marked `failed` when it restarts.

**Hardware awareness.** The API image has no torch. Workers send heartbeats (hardware incl. NVML GPU stats, torch/CUDA
versions, ONNX Runtime providers, and plugin availability) to Redis every few seconds. `/hardware`,
`/monitoring/gpu` and model availability in `/models/registry` are computed from live workers.

**Export.** `POST /models/{id}/export` creates a `ModelExport` + export `Job`. The worker calls
`TrainingEngine.export` → exporter → checks (ONNX checker, ORT inference, torch-vs-ORT numerical parity, dynamic batch,
names/dtypes) → `manifest.json` validated against `shared/schemas/model-manifest.schema.json` → zip bundle.

**Events.** Workers publish `job.status|progress|metrics|log|checkpoint` and `export.status` to Redis pub/sub; the
API relays them to browsers through SSE (`/api/v1/events`). The DB stays the source of truth; events are hints.

## Shared contracts (`shared/schemas`)
- `model-manifest.schema.json` — export manifest (backend writes, runtime reads; copy shipped inside the wheel).
- `dataset.schema.json` — dataset version snapshot.
- `training-config.schema.json` — training request envelope; adapter params are described by each adapter's schema.

## Security
Uploads: size limits, full image decode (`PIL.verify` + load, decompression-bomb limit), content hashing, sanitized
names. ZIP: no absolute paths / traversal / symlinks, file-count, total-size and compression-ratio limits, nothing
written before validation. Storage keys are normalized and confined to the storage root. Artifact downloads are
restricted to the model's own prefix. Optional API key (`X-API-Key`). Containers run as non-root; no credentials in
compose files.

## Known limitations / planned
- Segmentation annotation UI (Phase 6) — backend, import (image/mask pairs), training, export and runtime work.
- S3/MinIO storage backend (interface ready: `StorageBackend`).
- Multi-node GPU scheduling beyond per-host leases; user accounts/RBAC (single shared API key today).
- TorchScript export depends on the installed PyTorch providing `torch.jit` (checked at export time).
