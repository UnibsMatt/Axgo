from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.api.deps import container_dep, session_dep
from app.core.container import Container
from app.schemas import CheckpointOut, JobOut, LogsOut, MetricsOut, TrainingRequest, ValidationResult
from app.services.serializers import job_out
from app.services.training import TrainingService

router = APIRouter(tags=["training"])


def svc(s: Session = Depends(session_dep), c: Container = Depends(container_dep)) -> TrainingService:
    return TrainingService(s, c)


@router.post("/training/validate", response_model=ValidationResult)
def validate(body: TrainingRequest, service: TrainingService = Depends(svc)):
    return service.validate(body)


@router.post("/training/jobs", response_model=JobOut, status_code=201)
def submit(body: TrainingRequest, service: TrainingService = Depends(svc)):
    return job_out(service.submit(body))


@router.get("/training/jobs", response_model=list[JobOut])
def list_jobs(project_id: str | None = None, status: str | None = None, kind: str | None = None,
              limit: int = Query(100, ge=1, le=1000), service: TrainingService = Depends(svc)):
    return [job_out(j) for j in service.list(project_id=project_id, status=status, kind=kind, limit=limit)]


@router.get("/training/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, service: TrainingService = Depends(svc)):
    return job_out(service.get(job_id))


@router.post("/training/jobs/{job_id}/cancel", response_model=JobOut)
def cancel(job_id: str, force: bool = False, service: TrainingService = Depends(svc)):
    return job_out(service.cancel(job_id, force))


@router.post("/training/jobs/{job_id}/retry", response_model=JobOut, status_code=201)
def retry(job_id: str, service: TrainingService = Depends(svc)):
    return job_out(service.retry(job_id))


@router.delete("/training/jobs/{job_id}", status_code=204)
def delete(job_id: str, service: TrainingService = Depends(svc)):
    service.delete(job_id)
    return Response(status_code=204)


@router.get("/training/jobs/{job_id}/logs", response_model=LogsOut)
def logs(job_id: str, offset: int = Query(0, ge=0), service: TrainingService = Depends(svc)):
    lines, next_offset = service.logs(job_id, offset)
    return LogsOut(lines=lines, next_offset=next_offset)


@router.get("/training/jobs/{job_id}/metrics", response_model=MetricsOut)
def metrics(job_id: str, service: TrainingService = Depends(svc)):
    return MetricsOut(history=service.metrics(job_id))


@router.get("/training/jobs/{job_id}/checkpoints", response_model=list[CheckpointOut])
def checkpoints(job_id: str, service: TrainingService = Depends(svc)):
    return service.checkpoints(job_id)
