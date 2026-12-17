"""GPU-aware device allocation for training jobs.

A worker must lease a device before training on it. Leases prevent co-scheduling more jobs than
`slots_per_device` on one GPU, and a free-VRAM check prevents starting jobs that would not fit
(e.g. a GPU busy with other processes). Two implementations: Redis (multi-process/multi-worker)
and in-memory (inline queue / tests).
"""
from __future__ import annotations

import logging
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass
class Lease:
    device: str  # "cpu" or "cuda:N"
    key: str | None = None
    reason: str = ""


class NoDeviceAvailable(Exception):
    """No GPU currently satisfies the request; the job should wait and retry."""


GpuProbe = Callable[[], list[dict]]  # returns gpu_stats()-like dicts


def _cuda_visible() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class GpuAllocator(ABC):
    def __init__(self, probe: GpuProbe, slots_per_device: int = 1, min_free_mb: int = 1024,
                 cuda_check: Callable[[], bool] = _cuda_visible) -> None:
        self.probe, self.slots, self.min_free_mb, self.cuda_check = probe, slots_per_device, min_free_mb, cuda_check

    @abstractmethod
    def _try_acquire(self, index: int, job_id: str) -> str | None: ...

    @abstractmethod
    def release(self, lease: Lease) -> None: ...

    def acquire(self, requested: str, job_id: str, required_mb: int = 0, cpu_fallback: bool = True) -> Lease:
        """requested: auto | cpu | cuda | cuda:N.

        auto → least-loaded GPU with enough VRAM and a free slot; CPU when no GPU exists at all.
        If GPUs exist but are all busy, raise NoDeviceAvailable so the job waits (it does not silently
        fall back to CPU, which could be orders of magnitude slower).
        """
        requested = (requested or "auto").lower()
        if requested == "cpu":
            return Lease("cpu", reason="CPU requested")
        if not self.cuda_check():
            if requested == "auto" and cpu_fallback:
                return Lease("cpu", reason="No CUDA device visible to this worker; using CPU")
            raise RuntimeError(f"Device '{requested}' requested but CUDA is not available on this worker")
        gpus = self.probe()
        if requested.startswith("cuda:"):
            idx = int(requested.split(":")[1])
            gpus = [g for g in gpus if g["index"] == idx]
            if not gpus:
                raise RuntimeError(f"GPU {idx} not present on this worker")
        need = max(required_mb, self.min_free_mb)
        candidates = sorted((g for g in gpus if (g.get("memory_free_mb") or 0) >= need),
                            key=lambda g: (-(g.get("memory_free_mb") or 0), g.get("utilization_percent") or 0))
        for g in candidates:
            key = self._try_acquire(g["index"], job_id)
            if key:
                return Lease(f"cuda:{g['index']}", key, f"Leased GPU {g['index']} ({g.get('name')}), "
                                                        f"{g.get('memory_free_mb')} MB free")
        detail = ", ".join(f"GPU{g['index']}: {g.get('memory_free_mb')} MB free" for g in gpus)
        raise NoDeviceAvailable(f"Waiting for a GPU with ≥{need} MB free and a free slot ({detail})")


class InMemoryGpuAllocator(GpuAllocator):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()
        self._leases: dict[int, set[str]] = {}

    def _try_acquire(self, index: int, job_id: str) -> str | None:
        with self._lock:
            holders = self._leases.setdefault(index, set())
            if len(holders) >= self.slots:
                return None
            holders.add(job_id)
            return f"{index}:{job_id}"

    def release(self, lease: Lease) -> None:
        if not lease.key:
            return
        index, job_id = lease.key.split(":", 1)
        with self._lock:
            self._leases.get(int(index), set()).discard(job_id)


class RedisGpuAllocator(GpuAllocator):
    """Slot keys `vp:gpu:{host}:{index}:{slot}` with a TTL refreshed by the holder (crash-safe)."""

    TTL_S = 120

    def __init__(self, redis_client, *args, host: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.redis = redis_client
        self.host = host or socket.gethostname()
        self._refreshers: dict[str, threading.Event] = {}

    def _try_acquire(self, index: int, job_id: str) -> str | None:
        for slot in range(self.slots):
            key = f"vp:gpu:{self.host}:{index}:{slot}"
            if self.redis.set(key, job_id, nx=True, ex=self.TTL_S):
                self._start_refresh(key, job_id)
                return key
        return None

    def _start_refresh(self, key: str, job_id: str) -> None:
        stop = threading.Event()
        self._refreshers[key] = stop

        def run() -> None:
            while not stop.wait(self.TTL_S / 3):
                try:
                    if self.redis.get(key) in (job_id, job_id.encode()):
                        self.redis.expire(key, self.TTL_S)
                except Exception:  # pragma: no cover
                    logger.warning("Failed to refresh GPU lease %s", key)

        threading.Thread(target=run, daemon=True, name=f"gpu-lease-{key}").start()

    def release(self, lease: Lease) -> None:
        if not lease.key:
            return
        stop = self._refreshers.pop(lease.key, None)
        if stop:
            stop.set()
        try:
            self.redis.delete(lease.key)
        except Exception:  # pragma: no cover
            logger.warning("Failed to release GPU lease %s", lease.key)


def wait_for_device(allocator: GpuAllocator, requested: str, job_id: str, required_mb: int,
                    timeout_s: float, poll_s: float = 5.0, on_wait: Callable[[str], None] | None = None) -> Lease:
    """Blocking helper for the inline queue (the Celery path retries the task instead)."""
    deadline = time.time() + timeout_s
    while True:
        try:
            return allocator.acquire(requested, job_id, required_mb)
        except NoDeviceAvailable as exc:
            if time.time() > deadline:
                raise
            if on_wait:
                on_wait(str(exc))
            time.sleep(poll_s)
