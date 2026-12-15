"""Pydantic request and response schemas for TruthGuard AI REST endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelStatusItem(BaseModel):
    """Availability status of an individual ML model."""

    key: str
    display_name: str
    modality: str
    task_description: str
    labels: list[str]
    available: bool
    status: Literal["available", "unavailable"]
    reason: str
    artifact_path: str
    metadata: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Service health and model readiness summary."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    database: Literal["ok", "error"]
    models: dict[str, ModelStatusItem]


class ModelsResponse(BaseModel):
    """Detailed listing of registered detection pipelines and availability."""

    models: dict[str, ModelStatusItem]


class TextDetectionRequest(BaseModel):
    """Request payload for text-based fake news detection."""

    headline: str = Field(default="", description="Optional or standalone news headline.")
    article: str = Field(default="", description="Full news article body text.")
    model_type: Literal["tfidf", "bert"] = Field(
        default="tfidf",
        description="Text detection model pipeline to run.",
    )


class WordInfluence(BaseModel):
    """Word-level contribution explaining a text classification decision."""

    word: str
    weight: float
    direction: Literal["REAL", "FAKE"]


class TextDetectionResponse(BaseModel):
    """Response payload for text-based fake news detection."""

    analysis_id: str
    prediction: Literal["REAL", "FAKE"]
    confidence: float = Field(ge=0.0, le=100.0)
    probabilities: dict[str, float]
    model_key: str
    model_version: str | None = None
    influential_words: list[WordInfluence]
    explanation_summary: str
    created_at: str


class ImageDetectionResponse(BaseModel):
    """Response payload for PyTorch image forensics detection."""

    analysis_id: str
    pipeline: Literal["image_ai_generated", "image_manipulated"]
    prediction: str
    confidence: float = Field(ge=0.0, le=100.0)
    probabilities: dict[str, float]
    model_key: str
    model_version: str | None = None
    image_metadata: dict[str, Any]
    explanation: dict[str, Any]
    created_at: str


class AnalysisRecordResponse(BaseModel):
    """Stored verification record retrieved from SQLite history."""

    id: str
    modality: str
    model_key: str
    model_version: str | None = None
    input_preview: str
    input_hash: str
    prediction: str
    confidence: float
    explanation: dict[str, Any]
    created_at: str


class HistoryListResponse(BaseModel):
    """Paginated list of stored verification history records."""

    items: list[AnalysisRecordResponse]
    total: int
    limit: int
    offset: int


class DeleteHistoryResponse(BaseModel):
    """Confirmation payload after deleting a history record."""

    status: Literal["deleted"]
    id: str
