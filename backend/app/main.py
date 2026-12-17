"""FastAPI application factory. Only HTTP concerns live here; no training code is imported."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.deps import require_api_key
from app.api.v1 import annotations, datasets, models, projects, system, training
from app.core.config import Settings, get_settings
from app.core.container import Container, get_container, set_container
from app.core.exceptions import PlatformError
from app.core.logging import configure_logging

logger = logging.getLogger("api")


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    if container is not None:
        set_container(container)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        c = get_container()
        if c.settings.database_url.startswith("sqlite"):
            c.db.create_all()  # dev convenience; PostgreSQL deployments run `alembic upgrade head`
        reg = c.registry
        logger.info("Vision Platform %s | queue=%s | %d model plugins | plugin errors: %s", __version__,
                    c.settings.job_queue, len(reg.list()), reg.load_errors or "none")
        if c.settings.job_queue == "inline":
            logger.warning("Inline job queue: training runs inside the API process (development only)")
        from app.infrastructure.hardware import detect_hardware

        hw = detect_hardware()
        logger.info("API host: %s | torch=%s | GPUs visible to API: %d", hw["os"], hw["torch"].get("version"),
                    len(hw.get("gpus") or []))
        yield
        queue = c.__dict__.get("queue")
        if queue is not None and hasattr(queue, "shutdown"):
            queue.shutdown()

    app = FastAPI(title="Vision Platform API", version=__version__, lifespan=lifespan,
                  description="Computer vision dataset, annotation, training, registry and export platform.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(PlatformError)
    async def platform_error(_: Request, exc: PlatformError):
        return JSONResponse(status_code=exc.status_code,
                            content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}})

    @app.exception_handler(RequestValidationError)
    async def request_validation(_: Request, exc: RequestValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "validation_failed",
                                                                "message": "Invalid request", "details": details}})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error",
                                                                "message": "Internal server error", "details": None}})

    v1 = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
    for module in (system, projects, datasets, annotations, training, models):
        v1.include_router(module.router)
    app.include_router(v1)
    return app


app = create_app()
