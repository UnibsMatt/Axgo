"""Health, hardware, monitoring and the SSE event stream."""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import __version__
from app.api.deps import container_dep, session_dep
from app.core.container import Container
from app.services.monitoring import MonitoringService

router = APIRouter(tags=["system"])
HEARTBEAT_S = 15


@router.get("/health")
def health(c: Container = Depends(container_dep)):
    db = "ok"
    try:
        with c.db.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        db = "error"
    redis_state = "disabled"
    if c.settings.job_queue == "celery" or c.settings.event_bus == "redis":
        try:
            import redis

            redis.Redis.from_url(c.settings.redis_url, socket_connect_timeout=1).ping()
            redis_state = "ok"
        except Exception:
            redis_state = "unavailable"
    return {"status": "ok" if db == "ok" and redis_state != "unavailable" else "degraded", "version": __version__,
            "database": db, "redis": redis_state, "queue": c.settings.job_queue}


@router.get("/hardware")
def hardware(s: Session = Depends(session_dep), c: Container = Depends(container_dep)):
    return MonitoringService(s, c).hardware()


@router.get("/monitoring/overview")
def overview(s: Session = Depends(session_dep), c: Container = Depends(container_dep)):
    return MonitoringService(s, c).overview()


@router.get("/monitoring/system")
def system(s: Session = Depends(session_dep), c: Container = Depends(container_dep)):
    return MonitoringService(s, c).system()


@router.get("/monitoring/gpu")
def gpu(s: Session = Depends(session_dep), c: Container = Depends(container_dep)):
    return MonitoringService(s, c).gpu()


def _matches(event: dict, job_id: str | None, topics: set[str]) -> bool:
    etype = event.get("type", "")
    topic = "exports" if etype.startswith("export.") else "jobs"
    if topics and topic not in topics:
        return False
    if job_id:
        data = event.get("data") or {}
        return data.get("job_id") == job_id or data.get("id") == job_id
    return True


@router.get("/events")
async def events(request: Request, job_id: str | None = None, topics: str | None = Query(None),
                 c: Container = Depends(container_dep)):
    wanted = {t for t in (topics or "").split(",") if t}

    async def stream() -> AsyncIterator[str]:
        subscription = c.events.subscribe()
        queue: asyncio.Queue = asyncio.Queue()

        async def pump() -> None:
            async for event in subscription:
                await queue.put(event)

        task = asyncio.create_task(pump())
        try:
            yield "retry: 3000\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
                except asyncio.TimeoutError:
                    yield f"event: heartbeat\ndata: {json.dumps({'timestamp': asyncio.get_running_loop().time()})}\n\n"
                    continue
                if _matches(event, job_id, wanted):
                    yield f"event: {event['type']}\ndata: {json.dumps(event['data'], default=str)}\n\n"
        finally:
            task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
