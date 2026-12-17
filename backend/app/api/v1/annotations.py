from __future__ import annotations

from fastapi import APIRouter, Depends, File, Response, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import container_dep, session_dep
from app.core.container import Container
from app.core.exceptions import PayloadTooLarge
from app.schemas import AnnotationBulk, AnnotationOut, AnnotationUpsert
from app.services.annotations import AnnotationService
from app.services.serializers import annotation_out

router = APIRouter(tags=["annotations"])


def svc(s: Session = Depends(session_dep), c: Container = Depends(container_dep)) -> AnnotationService:
    return AnnotationService(s, c)


@router.get("/annotations", response_model=list[AnnotationOut])
def list_annotations(dataset_id: str, item_ids: str | None = None, service: AnnotationService = Depends(svc)):
    ids = [i for i in (item_ids or "").split(",") if i] or None
    return [annotation_out(a) for a in service.list(dataset_id, ids)]


@router.post("/annotations", response_model=AnnotationOut)
def upsert_annotation(body: AnnotationUpsert, service: AnnotationService = Depends(svc)):
    return annotation_out(service.upsert(body))


@router.post("/annotations/bulk")
def bulk_annotations(body: AnnotationBulk, service: AnnotationService = Depends(svc)):
    return {"updated": service.bulk(body)}


@router.delete("/annotations/{item_id}", status_code=204)
def reset_annotation(item_id: str, service: AnnotationService = Depends(svc)):
    service.reset(item_id)
    return Response(status_code=204)


@router.put("/annotations/{item_id}/mask", response_model=AnnotationOut)
async def put_mask(item_id: str, file: UploadFile = File(...), service: AnnotationService = Depends(svc)):
    limit = 64 * 2**20
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge("Mask too large")
    return annotation_out(service.save_mask(item_id, data))


@router.get("/annotations/{item_id}/mask")
def get_mask(item_id: str, service: AnnotationService = Depends(svc)):
    key = service.mask_key(item_id)
    return Response(service.c.storage.get_bytes(key), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=86400, immutable"})


@router.delete("/annotations/{item_id}/mask", response_model=AnnotationOut)
def delete_mask(item_id: str, service: AnnotationService = Depends(svc)):
    return annotation_out(service.delete_mask(item_id))
