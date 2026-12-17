from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from app.api.deps import container_dep, session_dep
from app.core.container import Container
from app.schemas import ClassCreate, ClassOut, ClassUpdate, ProjectCreate, ProjectOut, ProjectUpdate
from app.services.projects import ProjectService

router = APIRouter(tags=["projects"])


def svc(s: Session = Depends(session_dep), c: Container = Depends(container_dep)) -> ProjectService:
    return ProjectService(s, c)


@router.get("/projects", response_model=list[ProjectOut])
def list_projects(service: ProjectService = Depends(svc)):
    return service.list()


@router.post("/projects", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectCreate, service: ProjectService = Depends(svc)):
    return service.create(body)


@router.get("/projects/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, service: ProjectService = Depends(svc)):
    return service.get(project_id)


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def update_project(project_id: str, body: ProjectUpdate, service: ProjectService = Depends(svc)):
    return service.update(project_id, body)


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: str, service: ProjectService = Depends(svc)):
    service.delete(project_id)
    return Response(status_code=204)


@router.get("/projects/{project_id}/classes", response_model=list[ClassOut])
def list_classes(project_id: str, service: ProjectService = Depends(svc)):
    return service.list_classes(project_id)


@router.post("/projects/{project_id}/classes", response_model=ClassOut, status_code=201)
def create_class(project_id: str, body: ClassCreate, service: ProjectService = Depends(svc)):
    return service.create_class(project_id, body)


@router.patch("/classes/{class_id}", response_model=ClassOut)
def update_class(class_id: str, body: ClassUpdate, service: ProjectService = Depends(svc)):
    return service.update_class(class_id, body)


@router.delete("/classes/{class_id}", status_code=204)
def delete_class(class_id: str, service: ProjectService = Depends(svc)):
    service.delete_class(class_id)
    return Response(status_code=204)
