"""FastAPI application factory and ASGI entrypoint for TruthGuard AI."""

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes import health, history, image_detection, text_detection
from backend.services.database import AnalysisDatabase
from backend.services.model_registry import ModelRegistry
from backend.services.prewarm import prewarm_configured_models
from backend.utils.config import Settings, get_settings
from backend.utils.exceptions import register_exception_handlers


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage, verify configuration, and optionally pre-warm models."""
    settings = get_settings()
    settings.resolved_models_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_datasets_dir.mkdir(parents=True, exist_ok=True)
    db = AnalysisDatabase(settings.resolved_database_path)
    db.init_db()
    registry = ModelRegistry(settings)
    prewarm_configured_models(settings, registry)
    yield


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure a TruthGuard AI FastAPI instance."""
    settings = settings_override or get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "REST API for TruthGuard AI fake news text classification and "
            "separated AI-generated / manipulated image forensics."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    prefix = settings.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(history.router, prefix=prefix)
    app.include_router(text_detection.router, prefix=prefix)
    app.include_router(image_detection.router, prefix=prefix)

    return app


app = create_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.backend_host,
        port=cfg.backend_port,
        reload=cfg.debug,
    )
