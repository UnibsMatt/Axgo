# Training worker image (Celery + PyTorch + Anomalib + ONNX). Build context: repository root.
#
# CPU (default):  TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu    ONNXRUNTIME_PACKAGE=onnxruntime
# NVIDIA GPU:     TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132  ONNXRUNTIME_PACKAGE=onnxruntime-gpu
# PyTorch CUDA wheels bundle the CUDA runtime: only the host NVIDIA driver + NVIDIA Container Toolkit are needed.
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=">=2.4,<3"
ARG ONNXRUNTIME_PACKAGE=onnxruntime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STORAGE_ROOT=/data/storage \
    SHARED_DIR=/app/shared \
    TORCH_HOME=/data/cache/torch \
    HF_HOME=/data/cache/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTORCH_NVML_BASED_CUDA_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# 1) torch from the selected index, then pin it so later installs can't swap the build (CPU ↔ CUDA)
RUN pip install "torch${TORCH_VERSION}" torchvision --index-url ${TORCH_INDEX_URL} \
    && pip freeze | grep -iE '^(torch|torchvision)==' > /tmp/torch-constraints.txt \
    && cat /tmp/torch-constraints.txt

# 2) everything else, constrained to the torch build above
COPY backend/requirements.txt backend/requirements-worker.txt ./
RUN pip install -c /tmp/torch-constraints.txt -r requirements-worker.txt ${ONNXRUNTIME_PACKAGE}

COPY backend/ /app/
COPY shared/ /app/shared/
COPY scripts/check_gpu.py /app/scripts/check_gpu.py
RUN mkdir -p /data/storage /data/cache && chown -R app:app /data /app

USER app
HEALTHCHECK --interval=60s --timeout=20s --start-period=60s --retries=3 \
  CMD celery -A app.workers.tasks inspect ping -d "worker@$(hostname)" --timeout 10 > /dev/null || exit 1

# Prints GPU diagnostics, then starts the Celery worker (one job per process, see app/jobs/celery_app.py)
CMD ["sh", "-c", "python scripts/check_gpu.py --quiet-ok; exec celery -A app.workers.tasks worker -Q training -n worker@%h --concurrency=${WORKER_CONCURRENCY:-1} --loglevel=${LOG_LEVEL:-INFO}"]
