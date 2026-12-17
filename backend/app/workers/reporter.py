"""Reporter implementation that persists training telemetry and streams events.

Writes go through short-lived sessions so a long training loop never holds a DB transaction open.
Progress events are throttled; metrics/checkpoints/logs are always persisted.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.ml.contracts import JobCancelled
from app.models import Job, JobCheckpoint, JobMetric

logger = logging.getLogger(__name__)
PROGRESS_INTERVAL_S = 1.0


def _finite(values: dict[str, Any]) -> dict[str, float]:
    import math

    out = {}
    for k, v in values.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out[k] = f
    return out


class DbReporter:
    def __init__(self, container, job_id: str, log_path: Path, run_prefix: str) -> None:
        self.c, self.job_id, self.run_prefix = container, job_id, run_prefix
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self._last_progress = 0.0
        self._last_cancel_check = 0.0
        self._cancel_poll = container.settings.cancel_poll_seconds
        self._progress: dict[str, Any] = {}

    def close(self) -> None:
        try:
            self._log.close()
        except Exception:  # pragma: no cover
            pass

    # ---- Reporter protocol --------------------------------------------------------------
    def log(self, message: str, level: str = "info") -> None:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        line = f"{ts} {level.upper():7s} {message}"
        with self._lock:
            self._log.write(line + "\n")
        logger.log(logging.WARNING if level in ("warning", "error") else logging.INFO, "[job %s] %s", self.job_id, message)
        self.c.events.publish("job.log", {"job_id": self.job_id, "line": line, "level": level, "timestamp": ts})

    def metrics(self, values: dict[str, Any], *, epoch: int | None = None, step: int | None = None,
                phase: str = "train") -> None:
        clean = _finite(values)
        if not clean:
            return
        with self.c.db.session() as s:
            s.add(JobMetric(job_id=self.job_id, epoch=epoch, step=step, phase=phase, values=clean))
            job = s.get(Job, self.job_id)
            if job is not None:
                job.latest_metrics = {**(job.latest_metrics or {}), **clean}
                res = dict(job.resources or {})
                if "gpu_mem_peak_mb" in clean:
                    res["gpu_mem_peak_mb"] = max(res.get("gpu_mem_peak_mb", 0), clean["gpu_mem_peak_mb"])
                job.resources = res
        self.c.events.publish("job.metrics", {"job_id": self.job_id, "epoch": epoch, "step": step, "phase": phase,
                                              "values": clean,
                                              "timestamp": datetime.now(timezone.utc).isoformat()})

    def progress(self, *, epoch: int | None = None, total_epochs: int | None = None, step: int | None = None,
                 total_steps: int | None = None, message: str | None = None) -> None:
        for k, v in (("epoch", epoch), ("total_epochs", total_epochs), ("step", step), ("total_steps", total_steps),
                     ("message", message)):
            if v is not None:
                self._progress[k] = v
        p = self._progress
        if p.get("total_epochs"):
            done = (max(p.get("epoch", 1), 1) - 1) / p["total_epochs"]
            if p.get("total_steps"):
                done += (p.get("step", 0) / p["total_steps"]) / p["total_epochs"]
            p["percent"] = round(min(done * 100, 100), 1)
        now = time.time()
        if message is None and now - self._last_progress < PROGRESS_INTERVAL_S:
            return
        self._last_progress = now
        snapshot = dict(p)
        with self.c.db.session() as s:
            job = s.get(Job, self.job_id)
            if job is not None:
                job.progress = snapshot
        self.c.events.publish("job.progress", {"job_id": self.job_id, "progress": snapshot})

    def checkpoint(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path = Path(path)
        key = f"{self.run_prefix}/checkpoints/{path.name}"
        with self.c.db.session() as s:
            s.add(JobCheckpoint(job_id=self.job_id, name=path.name, storage_key=key,
                                epoch=(metadata or {}).get("epoch"), size_bytes=path.stat().st_size if path.exists() else 0,
                                meta=metadata or {}))
        self.c.events.publish("job.checkpoint", {"job_id": self.job_id, "name": path.name,
                                                 "epoch": (metadata or {}).get("epoch"), "metadata": metadata or {}})

    def check_cancelled(self) -> None:
        now = time.time()
        if now - self._last_cancel_check < self._cancel_poll:
            return
        self._last_cancel_check = now
        with self.c.db.session() as s:
            job = s.get(Job, self.job_id)
            if job is None or job.cancel_requested or job.status == "cancelled":
                raise JobCancelled(f"Job {self.job_id} cancelled")
