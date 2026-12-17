# Deployment

## Services
| Service | Image | GPU | Purpose |
|---|---|---|---|
| `frontend` | nginx + built SPA | no | Dashboard, reverse proxy for `/api` (port 8080) |
| `backend` | `backend/Dockerfile` (no torch) | no | FastAPI, runs `alembic upgrade head` on start (port 8000) |
| `worker` | `worker/Dockerfile` (torch, anomalib, onnx) | **yes (GPU override)** | Celery training/export worker |
| `postgres` | postgres:16 | no | Metadata |
| `redis` | redis:7 | no | Broker, events, GPU leases, worker heartbeats |

Volumes: `pgdata`, `redisdata`, `storage` (datasets/runs/models/exports, shared by backend + worker), `model-cache`
(pretrained weights downloaded by torchvision/Anomalib).

## CPU
```bash
cp .env.example .env            # set POSTGRES_PASSWORD (and optionally API_KEY)
docker compose up --build -d
open http://localhost:8080      # dashboard;  API docs: http://localhost:8000/docs
```

## NVIDIA GPU
Prerequisites on the host:
1. NVIDIA driver (`nvidia-smi` works on the host).
2. NVIDIA Container Toolkit:
   - **Linux (Ubuntu/Debian)**
     ```bash
     curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
     curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
       sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
       sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
     sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
     sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
     ```
   - **Windows**: Docker Desktop with the WSL 2 backend + a recent NVIDIA Windows driver (GPU support is built in;
     no toolkit install inside WSL needed).
3. Check: `docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi`

Start:
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker compose logs worker | grep check_gpu     # startup diagnostics
docker compose exec worker python scripts/check_gpu.py
```
The override rebuilds only the worker with CUDA PyTorch wheels (`TORCH_INDEX_URL=.../cu132`, which bundle the CUDA
runtime) and `onnxruntime-gpu`, and reserves the GPUs for it. The frontend, backend and databases never get GPU access.
CUDA 13.x wheels need a host driver >= 580 (Windows/WSL2: a current Game Ready/Studio driver). For older drivers pick
an older index, e.g. `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126` with `TORCH_VERSION="==2.14.1"`.

GPU scheduling knobs (`.env`): `WORKER_CONCURRENCY` (parallel jobs per worker container), `GPU_JOBS_PER_DEVICE`
(jobs sharing one GPU), `GPU_MIN_FREE_MB` (free VRAM required to start), `NVIDIA_VISIBLE_DEVICES`.
A job that cannot get a GPU stays `pending` ("waiting for a GPU…") and is retried; it never silently falls back to CPU
when GPUs exist. With no CUDA at all, `device=auto` trains on CPU and the dashboard says so.

Scale workers: `docker compose up -d --scale worker=2` (each registers its own heartbeat and leases).

## Troubleshooting
| Symptom | Fix |
|---|---|
| Dashboard: "No training worker is online" | `docker compose logs worker`; worker waits for a healthy backend |
| `check_gpu`: GPU visible but CUDA unavailable | You built the CPU worker: use the GPU override (`--build`) |
| Anomalib models "unavailable" | Reported per worker on `/hardware`; the API image intentionally lacks anomalib |
| EfficientAD / DRAEM fail at start | They download ImageNette / DTD on first use: the worker needs internet (cached in `model-cache`) |
| Upload rejected (413) | Raise `MAX_UPLOAD_MB` (nginx allows 1 GB per request) |

## Local development without Docker
```bash
python -m venv .venv && .venv/Scripts/pip install -r backend/requirements-dev.txt torch torchvision onnxruntime
cd backend && ../.venv/Scripts/uvicorn app.main:app --reload     # JOB_QUEUE=inline, SQLite (defaults)
cd frontend && npm install && npm run dev                          # http://localhost:5173 (proxies /api)
```
`JOB_QUEUE=inline` runs jobs in a thread of the API process — convenient for development, not for production.
Tests: `cd backend && ../.venv/Scripts/python -m pytest -q`, `cd frontend && npm test`,
`.venv/Scripts/python -m pytest runtime/tests -q`.
