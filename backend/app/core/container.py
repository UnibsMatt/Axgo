"""Dependency-injection container: builds and wires infrastructure once per process.

The API, workers, scripts and tests all obtain dependencies from here, so implementations
(storage, queue, event bus, worker registry) are swapped by configuration, never by code changes.
"""
from __future__ import annotations

import logging
import socket
from functools import cached_property

from app.core.config import Settings, get_settings
from app.events.bus import EventBus, MemoryEventBus, RedisEventBus
from app.infrastructure.database import Database
from app.infrastructure.gpu_allocator import GpuAllocator, InMemoryGpuAllocator, RedisGpuAllocator
from app.infrastructure.workers import MemoryWorkerRegistry, RedisWorkerRegistry, WorkerRegistry
from app.jobs.queue import InlineJobQueue, JobQueue
from app.ml.registry import ModelRegistry, get_registry
from app.storage import StorageBackend, create_storage

logger = logging.getLogger(__name__)


class Container:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @cached_property
    def db(self) -> Database:
        return Database(self.settings.database_url)

    @cached_property
    def storage(self) -> StorageBackend:
        return create_storage(self.settings)

    @cached_property
    def events(self) -> EventBus:
        if self.settings.event_bus == "redis":
            return RedisEventBus(self.settings.redis_url)
        return MemoryEventBus()

    @cached_property
    def registry(self) -> ModelRegistry:
        return get_registry().discover(self.settings.plugin_modules)

    @cached_property
    def workers(self) -> WorkerRegistry:
        if self.settings.job_queue == "celery":
            return RedisWorkerRegistry(self.settings.redis_url)
        return MemoryWorkerRegistry()

    @cached_property
    def queue(self) -> JobQueue:
        if self.settings.job_queue == "celery":
            from app.jobs.celery_app import celery_app
            from app.jobs.queue import CeleryJobQueue

            return CeleryJobQueue(celery_app, self.settings.redis_url)
        from app.workers.runner import JobRunner

        runner = JobRunner(self)
        return InlineJobQueue(lambda job_id: runner.run(job_id, blocking_gpu_wait=True))

    @cached_property
    def gpu_allocator(self) -> GpuAllocator:
        from app.infrastructure.hardware import gpu_stats

        kwargs = dict(probe=gpu_stats, slots_per_device=self.settings.gpu_jobs_per_device,
                      min_free_mb=self.settings.gpu_min_free_mb)
        if self.settings.job_queue == "celery":
            import redis

            return RedisGpuAllocator(redis.Redis.from_url(self.settings.redis_url), host=self.worker_name, **kwargs)
        return InMemoryGpuAllocator(**kwargs)

    @property
    def worker_name(self) -> str:
        return self.settings.worker_name or f"worker@{socket.gethostname()}"


_container: Container | None = None


def get_container() -> Container:
    global _container
    if _container is None:
        _container = Container()
    return _container


def set_container(container: Container | None) -> None:
    global _container
    _container = container
