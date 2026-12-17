"""Monitoring and hardware aggregation (API host + worker heartbeats)."""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.container import Container
from app.infrastructure.hardware import detect_hardware, device_summary, gpu_stats, system_stats
from app.models import Dataset, DatasetItem, ModelExport, ModelVersion, Project
from app.repositories import JobRepo

_storage_cache: dict[str, Any] = {"t": 0.0, "bytes": None}
_storage_lock = threading.Lock()
STORAGE_CACHE_S = 60


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MonitoringService:
    def __init__(self, session: Session, container: Container) -> None:
        self.s, self.c = session, container

    def _workers(self) -> list[dict[str, Any]]:
        workers = self.c.workers.list()
        if self.c.settings.job_queue == "inline" and not any(w["status"] == "online" for w in workers):
            # The API process itself executes jobs in inline mode.
            from app.infrastructure.workers import build_heartbeat

            hb = build_heartbeat(f"inline@{detect_hardware()['hostname']}", 1, [])
            self.c.workers.heartbeat(hb)
            workers = self.c.workers.list()
        return workers

    def hardware(self) -> dict[str, Any]:
        api = detect_hardware()
        workers = self._workers()
        online = [w for w in workers if w["status"] == "online"]
        summary = device_summary([w["hardware"] for w in online] if online else [api])
        if not online and self.c.settings.job_queue == "celery":
            summary["message"] = "No training worker is online. " + summary["message"]
        return {"api": api, "workers": workers, "summary": summary}

    def model_availability(self, key: str) -> dict[str, Any]:
        """A model is available if any online worker can run it (fallback: this process)."""
        online = [w for w in self._workers() if w["status"] == "online"]
        reasons = []
        for w in online:
            info = (w.get("plugins") or {}).get(key)
            if info and info.get("available"):
                return {"available": True, "reason": None}
            if info:
                reasons.append(f"{w['name']}: {info.get('reason')}")
        if not online:
            family, name = key.split("/", 1)
            avail = self.c.registry.get(family, name).availability()
            return {"available": avail.available, "reason": avail.reason or "no worker online"}
        return {"available": False, "reason": "; ".join(reasons) or "not reported by workers"}

    def overview(self) -> dict[str, Any]:
        s = self.s
        counts = JobRepo(s).status_counts()

        def count(model) -> int:
            return int(s.scalar(select(func.count()).select_from(model)) or 0)

        return {
            "projects": count(Project), "datasets": count(Dataset), "images": count(DatasetItem),
            "models": count(ModelVersion),
            "exports": int(s.scalar(select(func.count()).select_from(ModelExport)
                                    .where(ModelExport.status == "completed")) or 0),
            "jobs": {"total": sum(counts.values()),
                     **{k: counts.get(k, 0) for k in ("queued", "pending", "running", "completed", "failed",
                                                      "cancelled")}},
        }

    def _storage_used(self) -> int | None:
        with _storage_lock:
            if time.time() - _storage_cache["t"] > STORAGE_CACHE_S:
                try:
                    _storage_cache["bytes"] = self.c.storage.size("projects") if self.c.storage.exists("projects") else 0
                except Exception:
                    _storage_cache["bytes"] = None
                _storage_cache["t"] = time.time()
            return _storage_cache["bytes"]

    def system(self) -> dict[str, Any]:
        usage = self.c.storage.usage()
        stats = system_stats(usage.get("root"))
        workers = self._workers()
        return {
            "timestamp": _now(), **stats,
            "storage": {"backend": usage.get("backend"), "root": usage.get("root"), "used_bytes": self._storage_used()},
            "queue": self.c.queue.stats(),
            "workers_online": sum(1 for w in workers if w["status"] == "online"),
        }

    def gpu(self) -> dict[str, Any]:
        gpus = []
        workers = [w for w in self._workers() if w["status"] == "online"]
        if self.c.settings.job_queue == "inline":
            workers = []  # fresh local numbers below
            for g in gpu_stats():  # same name the runner stores in job.worker
                gpus.append({"worker": self.c.worker_name, **g})
        for w in workers:
            for g in w.get("hardware", {}).get("gpus", []):
                gpus.append({"worker": w["name"], **g})
        return {"timestamp": _now(), "gpus": gpus}
