"""FastAPI dependencies: container, DB session per request, optional API-key auth."""
from __future__ import annotations

from typing import Iterator

from fastapi import Depends, Header, Query, Request
from sqlalchemy.orm import Session

from app.core.container import Container, get_container
from app.core.exceptions import PlatformError
from app.core.security import check_api_key


class Unauthorized(PlatformError):
    status_code = 401
    code = "unauthorized"


def container_dep() -> Container:
    return get_container()


def session_dep(container: Container = Depends(container_dep)) -> Iterator[Session]:
    with container.db.session() as session:
        yield session


def require_api_key(request: Request, x_api_key: str | None = Header(default=None),
                    api_key: str | None = Query(default=None, include_in_schema=False),
                    container: Container = Depends(container_dep)) -> None:
    if not check_api_key(container.settings.api_key, x_api_key or api_key):
        raise Unauthorized("Missing or invalid API key")
