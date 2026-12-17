from __future__ import annotations

import os

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import container_dep, session_dep
from app.core.container import Container
from app.core.exceptions import NotFoundError, PayloadTooLarge
from app.repositories import ItemRepo
from app.schemas import (
    DatasetCreate,
    DatasetItemOut,
    DatasetOut,
    DatasetUpdate,
    DatasetVersionOut,
    ItemIds,
    ItemSplitRequest,
    Page,
    SplitRequest,
    UploadReport,
    VersionCreate,
)
from app.services.datasets import DatasetService
from app.services.serializers import item_out

router = APIRouter(tags=["datasets"])
CACHE = {"Cache-Control": "private, max-age=86400, immutable"}


def svc(s: Session = Depends(session_dep), c: Container = Depends(container_dep)) -> DatasetService:
    return DatasetService(s, c)


@router.get("/datasets", response_model=list[DatasetOut])
def list_datasets(project_id: str | None = None, service: DatasetService = Depends(svc)):
    return service.list(project_id)


@router.post("/datasets", response_model=DatasetOut, status_code=201)
def create_dataset(body: DatasetCreate, service: DatasetService = Depends(svc)):
    return service.create(body)


@router.get("/datasets/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, service: DatasetService = Depends(svc)):
    return service.to_out(service.datasets.require(dataset_id))


@router.patch("/datasets/{dataset_id}", response_model=DatasetOut)
def update_dataset(dataset_id: str, body: DatasetUpdate, service: DatasetService = Depends(svc)):
    return service.update(dataset_id, body)


@router.delete("/datasets/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str, service: DatasetService = Depends(svc)):
    service.delete(dataset_id)
    return Response(status_code=204)


@router.post("/datasets/{dataset_id}/upload", response_model=UploadReport)
async def upload(dataset_id: str, files: list[UploadFile] = File(...), import_format: str = Form("auto"),
                 split: str | None = Form(None), service: DatasetService = Depends(svc)):
    limit = service.c.settings.max_upload_mb * 2**20
    payload: list[tuple[str, bytes]] = []
    total = 0
    for f in files:
        data = await f.read(limit + 1)
        total += len(data)
        if len(data) > limit or total > limit * 4:
            raise PayloadTooLarge(f"Upload exceeds {service.c.settings.max_upload_mb} MB")
        payload.append((f.filename or "upload", data))
    if split not in (None, "", "train", "val", "test", "unassigned"):
        split = None
    return service.upload(dataset_id, payload, import_format, split or None)


@router.get("/datasets/{dataset_id}/images", response_model=Page[DatasetItemOut])
def list_images(dataset_id: str, offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=500),
                split: str | None = None, class_id: str | None = None, status: str | None = None,
                anomaly_label: str | None = None, search: str | None = None,
                service: DatasetService = Depends(svc)):
    service.datasets.require(dataset_id)
    rows, total = service.items.search(dataset_id, offset=offset, limit=limit, split=split, class_id=class_id,
                                       status=status, anomaly_label=anomaly_label, search=search)
    return Page[DatasetItemOut](items=[item_out(r) for r in rows], total=total, offset=offset, limit=limit)


def _item(service: DatasetService, dataset_id: str, item_id: str):
    item = ItemRepo(service.s).require(item_id)
    if item.dataset_id != dataset_id:
        raise NotFoundError("Image not found in this dataset")
    return item


def _media(name: str) -> str:
    ext = os.path.splitext(name)[1].lower()
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".bmp": "image/bmp",
            ".webp": "image/webp", ".tif": "image/tiff", ".tiff": "image/tiff"}.get(ext, "application/octet-stream")


@router.get("/datasets/{dataset_id}/images/{item_id}/file")
def image_file(dataset_id: str, item_id: str, service: DatasetService = Depends(svc)):
    item = _item(service, dataset_id, item_id)
    return Response(service.c.storage.get_bytes(item.storage_key), media_type=_media(item.storage_key), headers=CACHE)


@router.get("/datasets/{dataset_id}/images/{item_id}/thumbnail")
def image_thumbnail(dataset_id: str, item_id: str, service: DatasetService = Depends(svc)):
    item = _item(service, dataset_id, item_id)
    key = item.thumbnail_key or item.storage_key
    return Response(service.c.storage.get_bytes(key), media_type=_media(key), headers=CACHE)


@router.delete("/datasets/{dataset_id}/images/{item_id}", status_code=204)
def delete_image(dataset_id: str, item_id: str, service: DatasetService = Depends(svc)):
    _item(service, dataset_id, item_id)
    service.delete_items(dataset_id, [item_id])
    return Response(status_code=204)


@router.post("/datasets/{dataset_id}/images/delete")
def delete_images(dataset_id: str, body: ItemIds, service: DatasetService = Depends(svc)):
    return {"deleted": service.delete_items(dataset_id, body.item_ids)}


@router.get("/datasets/{dataset_id}/stats")
def dataset_stats(dataset_id: str, service: DatasetService = Depends(svc)):
    return service.stats(dataset_id)


@router.post("/datasets/{dataset_id}/splits")
def auto_split(dataset_id: str, body: SplitRequest, service: DatasetService = Depends(svc)):
    return service.auto_split(dataset_id, body)


@router.post("/datasets/{dataset_id}/items/split")
def set_split(dataset_id: str, body: ItemSplitRequest, service: DatasetService = Depends(svc)):
    return {"updated": service.set_split(dataset_id, body.item_ids, body.split)}


@router.get("/datasets/{dataset_id}/versions", response_model=list[DatasetVersionOut])
def list_versions(dataset_id: str, service: DatasetService = Depends(svc)):
    service.datasets.require(dataset_id)
    return service.versions.for_dataset(dataset_id)


@router.post("/datasets/{dataset_id}/versions", response_model=DatasetVersionOut, status_code=201)
def create_version(dataset_id: str, body: VersionCreate, service: DatasetService = Depends(svc)):
    return service.create_version(dataset_id, body.note)


@router.get("/datasets/{dataset_id}/export")
def export_dataset(dataset_id: str, background: BackgroundTasks, format: str = "manifest",
                   version_id: str | None = None, service: DatasetService = Depends(svc)):
    path = service.export_zip(dataset_id, format, version_id)
    background.add_task(path.unlink, missing_ok=True)
    d = service.datasets.require(dataset_id)
    return FileResponse(path, media_type="application/zip",
                        filename=f"{d.name.replace(' ', '_')}_{format}.zip", background=background)
