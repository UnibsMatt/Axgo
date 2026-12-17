# Vision Platform

Modular, Docker-based computer-vision MLOps platform: datasets → annotation → GPU-aware training → evaluation →
model registry → validated export (ONNX first) → standalone Python runtime (`vision-runtime` wheel).

| Model family | Framework | Architectures (built-in plugins) | Status |
|---|---|---|---|
| Classification | PyTorch / torchvision | ResNet-18/50, EfficientNet-B0, MobileNetV3-S/L, Tiny CNN | annotation + training + export + runtime |
| Anomaly detection / segmentation | **Anomalib** (+ built-in baseline) | PatchCore, PaDiM, EfficientAD, DRAEM, Feature-Gaussian | annotation (masks) + training + export + runtime |
| Semantic segmentation | PyTorch | U-Net, DeepLabV3 (MobileNetV3 / ResNet-50) | import + training + export + runtime; annotation UI **planned (Phase 6)** |

## Quick start (Docker)
```bash
cp .env.example .env                    # set POSTGRES_PASSWORD
docker compose up --build -d            # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d   # NVIDIA GPU (worker only)
```
Dashboard: http://localhost:8080 · API docs (OpenAPI): http://localhost:8000/docs.
GPU prerequisites and troubleshooting: [docs/deployment.md](docs/deployment.md).

## Workflow
1. **Project** — pick task type (classification / anomaly / segmentation), create classes (or defect categories).
2. **Dataset** — upload images, folders or ZIPs. Auto-import of ImageFolder, Anomalib/MVTec layout
   (`good/`, defect folders, `ground_truth/*_mask.png`) and image/mask pairs.
3. **Annotate** — classification gallery with keyboard shortcuts and bulk labelling; anomaly inspector with
   brush / eraser / polygon masks, zoom & pan, overlays and normal/anomalous/partial status.
4. **Split & version** — stratified splits (anomalies never in train); immutable dataset versions.
5. **Train** — wizard with forms generated from each model's config schema; device selection with GPU/VRAM hints.
6. **Monitor** — live status, metric curves, logs, checkpoints, GPU usage; cancel / force-cancel / retry.
7. **Registry** — versions, evaluation reports, compare, promote, artifacts.
8. **Export** — ONNX (validated vs PyTorch), TorchScript, state_dict, Anomalib checkpoint; each with a versioned
   `manifest.json`.
9. **Deploy** — `pip install vision_runtime-*.whl[onnx]`, then:
   ```python
   from vision_runtime import VisionModel
   model = VisionModel.load("./model_export")      # directory or .zip from the Export Center
   print(model.predict("./image.jpg", device="auto"))
   ```

## Repository
```
backend/    FastAPI API, services, ORM + Alembic, Celery worker code, ML engine (app/ml) + tests
worker/     Dockerfile of the training worker (CPU or CUDA build)
frontend/   React dashboard (Vite, TS, Tailwind, React Router, TanStack Query, Zustand, Recharts)
runtime/    vision-runtime package (pyproject, src/vision_runtime, tests)  → .whl
shared/     versioned JSON-schema contracts (model manifest, dataset snapshot, training request)
docs/       architecture, api, model-plugin-development, runtime, deployment, export-package, requirements
scripts/    check_gpu.py (GPU diagnostics), build_runtime.sh (wheel build)
```

## Documentation
- [Architecture](docs/architecture.md) — layers, flows (training, cancellation, GPU scheduling, export), security
- [REST API](docs/api.md) — endpoints and payloads (live OpenAPI at `/docs`)
- [Adding a model](docs/model-plugin-development.md) — implement an adapter, register it; nothing else changes
- [Export package](docs/export-package.md) and [Runtime](docs/runtime.md) — manifest contract, `vision-runtime` usage
- [Deployment](docs/deployment.md) — Docker CPU/GPU, NVIDIA Container Toolkit, scaling, troubleshooting

## Development & tests
```bash
python -m venv .venv
.venv/Scripts/pip install -r backend/requirements-dev.txt torch torchvision onnxruntime   # (Linux: .venv/bin/pip)
.venv/Scripts/pip install -e runtime[onnx,test]
cd backend && ../.venv/Scripts/python -m pytest -q        # ML engine, API, jobs, export → runtime round trip
cd frontend && npm install && npm test && npm run build
.venv/Scripts/python -m pytest runtime/tests -q
bash scripts/build_runtime.sh                              # → runtime/dist/vision_runtime-0.1.0-py3-none-any.whl
```
Local dev server without Docker: `cd backend && uvicorn app.main:app --reload` (SQLite + inline job queue) and
`cd frontend && npm run dev`.
