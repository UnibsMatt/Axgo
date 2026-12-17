"""Job queue abstraction. Celery+Redis in production; inline thread executor for dev/tests."""
from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

logger = logging.getLogger(__name__)

TRAINING_QUEUE = "training"
TASK_NAME = "vision_platform.run_job"


class JobQueue(ABC):
    name: str

    @abstractmethod
    def submit(self, job_id: str) -> str | None:
        """Enqueue a job; returns the backend task id."""

    @abstractmethod
    def revoke(self, task_id: str | None, *, terminate: bool = False) -> None:
        """Remove a queued task / terminate a running one (cooperative cancel goes through the DB flag)."""

    @abstractmethod
    def stats(self) -> dict[str, Any]: ...


class InlineJobQueue(JobQueue):
    """Runs jobs in a background thread of the current process. NOT for production: models load in-process."""

    name = "inline"

    def __init__(self, runner: Callable[[str], None], max_workers: int = 1) -> None:
        self._runner = runner
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="inline-job")
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._active: set[str] = set()

    def submit(self, job_id: str) -> str | None:
        with self._lock:
            self._pending.add(job_id)
        self._pool.submit(self._run, job_id)
        return f"inline-{job_id}"

    def _run(self, job_id: str) -> None:
        with self._lock:
            self._pending.discard(job_id)
            self._active.add(job_id)
        try:
            self._runner(job_id)
        except Exception:  # runner records failures itself
            logger.exception("Inline job %s crashed", job_id)
        finally:
            with self._lock:
                self._active.discard(job_id)

    def revoke(self, task_id: str | None, *, terminate: bool = False) -> None:
        # Queued jobs see status=cancelled when picked up; running ones stop via the cancel flag.
        return None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"backend": self.name, "length": len(self._pending), "active": len(self._active)}

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class CeleryJobQueue(JobQueue):
    name = "celery"

    def __init__(self, celery_app, redis_url: str) -> None:
        self.celery = celery_app
        self.redis_url = redis_url

    def submit(self, job_id: str) -> str | None:
        result = self.celery.send_task(TASK_NAME, args=[job_id], queue=TRAINING_QUEUE)
        return result.id

    def revoke(self, task_id: str | None, *, terminate: bool = False) -> None:
        if task_id:
            self.celery.control.revoke(task_id, terminate=terminate, signal="SIGTERM")

    def stats(self) -> dict[str, Any]:
        length = None
        try:
            import redis

            length = int(redis.Redis.from_url(self.redis_url).llen(TRAINING_QUEUE))
        except Exception as exc:
            logger.debug("queue length unavailable: %s", exc)
        return {"backend": self.name, "length": length, "active": None}
