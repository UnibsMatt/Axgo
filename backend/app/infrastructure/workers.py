"""Worker presence registry: workers publish heartbeats (hardware + plugin availability); the API reads them."""
from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Callable

logger = logging.getLogger(__name__)

STALE_AFTER_S = 30


def plugin_availability() -> dict[str, dict[str, Any]]:
    from app.ml.registry import get_registry

    reg = get_registry().discover()
    out = {}
    for adapter in reg.list():
        avail = adapter.availability()
        out[adapter.info.key] = {"available": avail.available, "reason": avail.reason}
    return out


def build_heartbeat(name: str, concurrency: int, active_jobs: list[str]) -> dict[str, Any]:
    from app.infrastructure.hardware import detect_hardware

    return {"name": name, "hostname": name.split("@")[-1], "last_seen": datetime.now(timezone.utc).isoformat(),
            "concurrency": concurrency, "active_jobs": active_jobs, "hardware": detect_hardware(),
            "plugins": plugin_availability()}


class WorkerRegistry(ABC):
    @abstractmethod
    def heartbeat(self, payload: dict[str, Any]) -> None: ...

    @abstractmethod
    def list(self) -> list[dict[str, Any]]: ...

    @staticmethod
    def _status(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            seen = datetime.fromisoformat(payload["last_seen"])
            age = (datetime.now(timezone.utc) - seen).total_seconds()
        except Exception:
            age = 1e9
        return {**payload, "status": "online" if age < STALE_AFTER_S else "stale"}


class MemoryWorkerRegistry(WorkerRegistry):
    def __init__(self) -> None:
        self._workers: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def heartbeat(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._workers[payload["name"]] = payload

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._status(p) for p in self._workers.values()]


class RedisWorkerRegistry(WorkerRegistry):
    PREFIX = "vp:worker:"

    def __init__(self, url: str) -> None:
        import redis

        self.redis = redis.Redis.from_url(url)

    def heartbeat(self, payload: dict[str, Any]) -> None:
        self.redis.set(self.PREFIX + payload["name"], json.dumps(payload, default=str), ex=STALE_AFTER_S * 4)

    def list(self) -> list[dict[str, Any]]:
        out = []
        try:
            for key in self.redis.scan_iter(self.PREFIX + "*"):
                raw = self.redis.get(key)
                if raw:
                    out.append(self._status(json.loads(raw)))
        except Exception as exc:
            logger.warning("Worker registry unavailable: %s", exc)
        return sorted(out, key=lambda w: w["name"])


class HeartbeatThread(threading.Thread):
    def __init__(self, registry: WorkerRegistry, name: str, concurrency: int, interval: float,
                 active_jobs: Callable[[], list[str]]) -> None:
        super().__init__(daemon=True, name="worker-heartbeat")
        self.registry, self.worker_name, self.concurrency = registry, name, concurrency
        self.interval, self.active_jobs = interval, active_jobs
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.registry.heartbeat(build_heartbeat(self.worker_name, self.concurrency, self.active_jobs()))
            except Exception as exc:  # pragma: no cover
                logger.warning("Heartbeat failed: %s", exc)
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


def wait_seconds(seconds: float) -> None:  # pragma: no cover - indirection for tests
    time.sleep(seconds)
