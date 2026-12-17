"""Celery application. Imported by the API (to send tasks) and by workers (to execute them)."""
from __future__ import annotations

from celery import Celery

from app.core.config import get_settings
from app.jobs.queue import TASK_NAME, TRAINING_QUEUE


def create_celery() -> Celery:
    settings = get_settings()
    app = Celery("vision_platform", broker=settings.redis_url, backend=settings.redis_url)
    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        task_acks_late=True,  # a crashed worker re-delivers queued work
        task_reject_on_worker_lost=False,  # ...but never re-runs a half-finished training automatically
        worker_prefetch_multiplier=1,  # one job at a time per process slot (GPU-friendly)
        worker_max_tasks_per_child=1,  # fresh process per job: GPU memory is always released
        task_routes={TASK_NAME: {"queue": TRAINING_QUEUE}},
        task_default_queue=TRAINING_QUEUE,
        broker_connection_retry_on_startup=True,
        result_expires=24 * 3600,
    )
    return app


celery_app = create_celery()
