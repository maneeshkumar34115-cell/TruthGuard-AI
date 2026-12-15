"""Environment-driven application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed settings loaded from environment variables and backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "TruthGuard AI"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    database_path: str = "truthguard.db"
    models_dir: str = "models"
    datasets_dir: str = "datasets"

    min_text_chars: int = Field(default=20, ge=1)
    max_headline_chars: int = Field(default=300, ge=10)
    max_article_chars: int = Field(default=20000, ge=50)

    max_image_size_mb: int = Field(default=10, ge=1, le=50)
    max_image_pixels: int = Field(default=25_000_000, ge=100_000)
    allowed_image_extensions: str = "jpg,jpeg,png,webp"

    tfidf_model_path: str = "tfidf_pipeline.joblib"
    tfidf_metadata_path: str = "tfidf_metadata.json"
    bert_model_dir: str = "bert_fake_news"
    bert_metadata_path: str = "bert_metadata.json"
    image_ai_model_path: str = "image_ai_detector.pt"
    image_ai_metadata_path: str = "image_ai_metadata.json"
    image_manipulation_model_path: str = "image_manipulation_detector.pt"
    image_manipulation_metadata_path: str = "image_manipulation_metadata.json"

    # Optional comma-separated models to pre-warm at startup (e.g. "tfidf" or "tfidf,bert")
    prewarm_models: str = ""

    def _resolve_backend_path(self, value: str) -> Path:
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
        return (BACKEND_DIR / candidate).resolve()

    @property
    def resolved_database_path(self) -> Path:
        """Absolute path to the SQLite database file."""
        return self._resolve_backend_path(self.database_path)

    @property
    def resolved_models_dir(self) -> Path:
        """Absolute path to the trained models directory."""
        return self._resolve_backend_path(self.models_dir)

    @property
    def resolved_datasets_dir(self) -> Path:
        """Absolute path to the datasets directory."""
        return self._resolve_backend_path(self.datasets_dir)

    @property
    def cors_origins_list(self) -> list[str]:
        """Parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_image_extensions_set(self) -> set[str]:
        """Normalized lowercase set of allowed image file extensions."""
        return {
            ext.strip().lower().lstrip(".")
            for ext in self.allowed_image_extensions.split(",")
            if ext.strip()
        }

    @property
    def max_image_size_bytes(self) -> int:
        """Maximum accepted image payload size in bytes."""
        return self.max_image_size_mb * 1024 * 1024

    @property
    def prewarm_models_list(self) -> list[str]:
        """Parsed list of model keys configured for optional startup pre-warming."""
        return [m.strip() for m in self.prewarm_models.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
