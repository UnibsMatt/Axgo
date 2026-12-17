"""Celery worker entrypoint: `celery -A app.workers.tasks worker -Q training`.

* one job per child process (`worker_max_tasks_per_child=1`) → GPU memory always freed,
* SIGTERM (forced cancel / shutdown) unwinds the job so its status is recorded,
* jobs waiting for a GPU are retried instead of blocking a worker slot,
* heartbeats publish hardware + plugin availability for the API/dashboard,
* on startup, jobs this worker left in 'running' (crash/restart) are marked failed.
"""
from __future__ import annotations

import logging
import signal

from celery.signals import worker_ready, worker_shutdown

from app.core.config import get_settings
from app.core.container import get_container
from app.core.logging import configure_logging
from app.jobs.celery_app import celery_app
from app.jobs.queue import TASK_NAME
from app.workers.runner import DeviceBusy, JobRunner

settings = get_settings()
configure_logging(settings.log_level, settings.log_json)
logger = logging.getLogger("worker")
_heartbeat = None


class _Terminated(SystemExit):
    pass


def _on_sigterm(signum, frame):  # pragma: no cover - signal path
    raise _Terminated(143)


@celery_app.task(name=TASK_NAME, bind=True, max_retries=None, acks_late=True)
def run_job(self, job_id: str) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:  # not in main thread (e.g. solo/threads pool)
        previous = None
    try:
        JobRunner(get_container()).run(job_id, blocking_gpu_wait=False)
    except DeviceBusy as exc:
        logger.info("Job %s waiting for GPU: %s", job_id, exc)
        raise self.retry(countdown=settings.gpu_wait_retry_seconds, exc=None)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


@worker_ready.connect
def _on_ready(sender=None, **kwargs):  # pragma: no cover - requires a running worker
    global _heartbeat
    container = get_container()
    container.db.create_all() if settings.database_url.startswith("sqlite") else None
    name = container.worker_name
    from app.infrastructure.hardware import detect_hardware
    from app.infrastructure.workers import HeartbeatThread
    from app.models import Job, utcnow

    hw = detect_hardware(refresh=True)
    gpus = hw.get("gpus") or []
    logger.info("Worker %s ready | torch=%s cuda=%s | GPUs: %s | ORT providers: %s", name,
                hw["torch"].get("version"), hw["torch"].get("cuda_available"),
                ", ".join(f"{g['index']}:{g['name']} ({g['memory_total_mb']} MB)" for g in gpus) or "none",
                hw["onnxruntime"].get("providers"))
    if gpus and not hw["torch"].get("cuda_available"):
        logger.warning("GPUs are visible but torch.cuda.is_available() is False: install a CUDA build of PyTorch "
                       "(see docs/deployment.md)")
    with container.db.session() as s:
        stale = s.query(Job).filter(Job.worker == name, Job.status.in_(["running", "pending"])).all()
        for job in stale:
            job.status, job.finished_at = "failed", utcnow()
            job.error = "Worker restarted while the job was running"
        if stale:
            logger.warning("Marked %d stale job(s) as failed", len(stale))
    concurrency = getattr(getattr(sender, "controller", None), "concurrency", None) or 1
    _heartbeat = HeartbeatThread(container.workers, name, int(concurrency), settings.worker_heartbeat_seconds,
                                 active_jobs=lambda: _active_jobs(container, name))
    _heartbeat.start()


def _active_jobs(container, name: str) -> list[str]:
    from app.models import Job

    with container.db.session() as s:
        return [j.id for j in s.query(Job).filter(Job.worker == name, Job.status == "running").all()]


@worker_shutdown.connect
def _on_shutdown(**kwargs):  # pragma: no cover
    if _heartbeat is not None:
        _heartbeat.stop()
