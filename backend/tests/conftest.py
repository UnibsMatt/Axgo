from __future__ import annotations

import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.container import Container, set_container


@pytest.fixture()
def container(tmp_path):
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}", storage_root=tmp_path / "storage",
                        job_queue="inline", event_bus="memory", environment="test", cancel_poll_seconds=0.0,
                        gpu_min_free_mb=0)
    c = Container(settings)
    c.db.create_all()
    set_container(c)
    yield c
    queue = c.__dict__.get("queue")
    if queue is not None:
        queue.shutdown()
    set_container(None)


@pytest.fixture()
def client(container):
    from app.main import create_app

    app = create_app(container.settings, container)
    with TestClient(app) as tc:
        yield tc


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def wait_job(client, job_id: str, timeout: float = 180.0, statuses=("completed", "failed", "cancelled")) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/v1/training/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish: {job}")
