"""FastAPI dependency providers for settings, database, and model registry."""

from fastapi import Depends

from backend.services.database import AnalysisDatabase
from backend.services.model_registry import ModelRegistry
from backend.utils.config import Settings, get_settings


def get_app_settings() -> Settings:
    """Provide application settings."""
    return get_settings()


def get_database(
    settings: Settings = Depends(get_app_settings),
) -> AnalysisDatabase:
    """Provide SQLite persistence repository."""
    return AnalysisDatabase(settings.resolved_database_path)


def get_model_registry(
    settings: Settings = Depends(get_app_settings),
) -> ModelRegistry:
    """Provide model availability registry."""
    return ModelRegistry(settings)
