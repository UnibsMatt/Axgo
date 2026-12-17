"""Application settings, loaded from environment variables (prefix-free, see .env.example)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def _default_shared_dir() -> Path:
    for candidate in (_BACKEND_ROOT / "shared", _BACKEND_ROOT.parent / "shared"):
        if (candidate / "schemas").is_dir():
            return candidate
    return _BACKEND_ROOT.parent / "shared"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Vision Platform"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False

    # Database
    database_url: str = "sqlite:///./storage/vision_platform.db"

    # Redis / queue
    redis_url: str = "redis://localhost:6379/0"
    job_queue: Literal["celery", "inline"] = Field(
        default="inline",
        description="'celery' for production (Redis broker + worker processes). "
        "'inline' runs jobs in a background thread of the API process (development/tests only).",
    )
    event_bus: Literal["redis", "memory"] = "memory"

    # Storage
    storage_backend: Literal["local"] = "local"
    storage_root: Path = Path("./storage")
    shared_dir: Path = Field(default_factory=_default_shared_dir)

    # Security
    api_key: str | None = Field(default=None, description="If set, every request must provide X-API-Key")
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]
    max_upload_mb: int = 200
    max_zip_uncompressed_mb: int = 4096
    max_zip_files: int = 50_000
    max_image_pixels: int = 100_000_000

    # Training / workers
    plugin_modules: list[str] = Field(default_factory=list, description="Extra plugin modules to import")
    worker_heartbeat_seconds: int = 5
    gpu_min_free_mb: int = 1024
    gpu_jobs_per_device: int = 1
    gpu_wait_retry_seconds: int = 15
    cancel_poll_seconds: float = 2.0
    worker_name: str | None = None

    @property
    def schemas_dir(self) -> Path:
        return self.shared_dir / "schemas"


@lru_cache
def get_settings() -> Settings:
    return Settings()
