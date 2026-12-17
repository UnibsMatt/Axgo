"""Model plugins (architectures) and trained model versions."""
from __future__ import annotations

from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from app.api.deps import container_dep, session_dep
from app.core.container import Container
from app.schemas import ArtifactOut, CompareOut, ExportCreate, ExportOut, ModelOut, ModelUpdate
from app.services.models import ModelService
from app.services.monitoring import MonitoringService
from app.services.serializers import export_out

router = APIRouter(tags=["models"])


def svc(s: Session = Depends(session_dep), c: Container = Depends(container_dep)) -> ModelService:
    return ModelService(s, c)


def _describe(adapter_cls, monitoring: MonitoringService) -> dict:
    desc = adapter_cls.describe()
    desc["availability"] = monitoring.model_availability(adapter_cls.info.key)
    return desc


@router.get("/models/registry")
def registry(family: str | None = None, s: Session = Depends(session_dep), c: Container = Depends(container_dep)):
    monitoring = MonitoringService(s, c)
    return [_describe(a, monitoring) for a in c.registry.list(family)]


@router.get("/models/registry/{family}/{name}")
def registry_item(family: str, name: str, s: Session = Depends(session_dep), c: Container = Depends(container_dep)):
    return _describe(c.registry.get(family, name), MonitoringService(s, c))


@router.get("/models", response_model=list[ModelOut])
def list_models(project_id: str | None = None, family: str | None = None, status: str | None = None,
                service: ModelService = Depends(svc)):
    return service.list(project_id=project_id, family=family, status=status)


@router.get("/models/compare", response_model=CompareOut)
def compare(ids: str, service: ModelService = Depends(svc)):
    return service.compare([i for i in ids.split(",") if i])


@router.get("/models/{model_id}", response_model=ModelOut)
def get_model(model_id: str, service: ModelService = Depends(svc)):
    return service.out(service.get(model_id))


@router.patch("/models/{model_id}", response_model=ModelOut)
def update_model(model_id: str, body: ModelUpdate, service: ModelService = Depends(svc)):
    return service.out(service.update(model_id, body))


@router.delete("/models/{model_id}", status_code=204)
def delete_model(model_id: str, service: ModelService = Depends(svc)):
    service.delete(model_id)
    return Response(status_code=204)


@router.post("/models/{model_id}/promote", response_model=ModelOut)
def promote(model_id: str, service: ModelService = Depends(svc)):
    return service.out(service.promote(model_id))


@router.post("/models/{model_id}/export", response_model=ExportOut, status_code=202)
def export_model(model_id: str, body: ExportCreate, service: ModelService = Depends(svc)):
    return export_out(service.request_export(model_id, body))


@router.get("/models/{model_id}/exports", response_model=list[ExportOut])
def list_exports(model_id: str, service: ModelService = Depends(svc)):
    return [export_out(e) for e in service.list_exports(model_id)]


@router.get("/exports/{export_id}", response_model=ExportOut)
def get_export(export_id: str, service: ModelService = Depends(svc)):
    return export_out(service.get_export(export_id))


@router.get("/exports/{export_id}/download")
def download_export(export_id: str, service: ModelService = Depends(svc)):
    e = service.get_export(export_id)
    key = service.export_bundle_key(export_id)
    m = service.get(e.model_id)
    filename = f"{m.name}_v{m.version}_{e.format}.zip".replace(" ", "_")
    with service.c.storage.local_path(key) as path:
        data = path.read_bytes()
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/models/{model_id}/artifacts", response_model=list[ArtifactOut])
def artifacts(model_id: str, service: ModelService = Depends(svc)):
    return service.artifacts(model_id)


@router.get("/models/{model_id}/artifacts/download")
def download_artifact(model_id: str, key: str, service: ModelService = Depends(svc)):
    key = service.artifact_key(model_id, key)
    name = PurePosixPath(key).name
    return Response(service.c.storage.get_bytes(key), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
