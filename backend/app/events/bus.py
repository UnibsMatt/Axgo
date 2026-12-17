"""Event bus: workers publish job events, the API streams them to browsers over SSE.

publish() is synchronous (called from worker threads/processes); subscribe() is async (SSE handlers).
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)

CHANNEL = "vp:events"


def make_event(type_: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"type": type_, "data": data, "timestamp": datetime.now(timezone.utc).isoformat()}


class EventBus(ABC):
    @abstractmethod
    def publish(self, type_: str, data: dict[str, Any]) -> None: ...

    @abstractmethod
    def subscribe(self) -> AsyncIterator[dict[str, Any]]: ...

    def close(self) -> None:  # pragma: no cover
        pass


class MemoryEventBus(EventBus):
    """In-process bus (inline queue / tests). Thread-safe publish into asyncio subscriber queues."""

    def __init__(self) -> None:
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()

    def publish(self, type_: str, data: dict[str, Any]) -> None:
        event = make_event(type_, data)
        with self._lock:
            subs = list(self._subs)
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:  # loop closed
                pass

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        entry = (asyncio.get_running_loop(), queue)
        with self._lock:
            self._subs.append(entry)
        try:
            while True:
                yield await queue.get()
        finally:
            with self._lock:
                self._subs.remove(entry)


class RedisEventBus(EventBus):
    def __init__(self, url: str) -> None:
        import redis

        self.url = url
        self._client = redis.Redis.from_url(url)

    def publish(self, type_: str, data: dict[str, Any]) -> None:
        try:
            self._client.publish(CHANNEL, json.dumps(make_event(type_, data), default=str))
        except Exception as exc:  # events are best-effort; persistence is the source of truth
            logger.warning("Event publish failed: %s", exc)

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        import redis.asyncio as aioredis

        client = aioredis.Redis.from_url(self.url)
        pubsub = client.pubsub()
        await pubsub.subscribe(CHANNEL)
        try:
            async for message in pubsub.listen():
                if message.get("type") == "message":
                    yield json.loads(message["data"])
        finally:
            await pubsub.unsubscribe(CHANNEL)
            await pubsub.aclose() if hasattr(pubsub, "aclose") else await pubsub.close()
            await client.aclose() if hasattr(client, "aclose") else await client.close()
