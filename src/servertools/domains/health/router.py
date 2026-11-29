from typing import Annotated

from fastapi import APIRouter, Depends

from servertools.core.config import Settings, get_settings
from servertools.domains.health.schemas import HealthResponse
from servertools.domains.health.service import HealthService

router = APIRouter(prefix="/health", tags=["health"])


def get_health_service(settings: Annotated[Settings, Depends(get_settings)]) -> HealthService:
    return HealthService(app_name=settings.app_name, app_env=settings.app_env)


@router.get("", response_model=HealthResponse)
def health_check(service: Annotated[HealthService, Depends(get_health_service)]) -> HealthResponse:
    snapshot = service.check()
    return HealthResponse(status=snapshot.status, app=snapshot.app, env=snapshot.env)
