"""Health check and model readiness endpoints."""

from fastapi import APIRouter, Depends

from backend.dependencies import get_app_settings, get_database, get_model_registry
from backend.schemas import HealthResponse, ModelStatusItem, ModelsResponse
from backend.services.database import AnalysisDatabase
from backend.services.model_registry import ModelRegistry
from backend.utils.config import Settings

router = APIRouter(tags=["Health & Models"])


@router.get("/health", response_model=HealthResponse)
async def get_health(
    settings: Settings = Depends(get_app_settings),
    db: AnalysisDatabase = Depends(get_database),
    registry: ModelRegistry = Depends(get_model_registry),
) -> HealthResponse:
    """Return service health, SQLite status, and honest per-model readiness."""
    db_ok = db.health_check()
    statuses = {
        key: ModelStatusItem(**status_info.to_dict())
        for key, status_info in registry.list_statuses().items()
    }
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        database="ok" if db_ok else "error",
        models=statuses,
    )


@router.get("/models", response_model=ModelsResponse)
async def list_models(
    registry: ModelRegistry = Depends(get_model_registry),
) -> ModelsResponse:
    """Return availability and metadata for all registered detection models."""
    statuses = {
        key: ModelStatusItem(**status_info.to_dict())
        for key, status_info in registry.list_statuses().items()
    }
    return ModelsResponse(models=statuses)
