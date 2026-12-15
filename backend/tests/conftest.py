"""Shared pytest fixtures creating isolated temp SQLite and model directories."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.services.database import AnalysisDatabase
from backend.utils.config import Settings, get_settings


@pytest.fixture()
def test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Configure isolated settings pointing at temporary directories."""
    db_path = tmp_path / "test_truthguard.db"
    models_dir = tmp_path / "models"
    datasets_dir = tmp_path / "datasets"
    models_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("DATASETS_DIR", str(datasets_dir))
    monkeypatch.setenv("MAX_IMAGE_SIZE_MB", "1")
    monkeypatch.setenv("MIN_TEXT_CHARS", "20")

    get_settings.cache_clear()
    settings = get_settings()
    yield settings
    get_settings.cache_clear()


@pytest.fixture()
def test_db(test_settings: Settings) -> AnalysisDatabase:
    """Return an initialized temporary SQLite database instance."""
    db = AnalysisDatabase(test_settings.resolved_database_path)
    db.init_db()
    return db


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Return a FastAPI TestClient wired to isolated test settings."""
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client
