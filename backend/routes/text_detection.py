"""Text-based fake news detection endpoint."""

from fastapi import APIRouter, Depends

from backend.dependencies import get_app_settings, get_database, get_model_registry
from backend.schemas import TextDetectionRequest, TextDetectionResponse, WordInfluence
from backend.services.database import AnalysisDatabase
from backend.services.model_registry import ModelRegistry
from backend.services.text_bert_service import predict_with_bert
from backend.services.text_tfidf_service import predict_with_tfidf
from backend.utils.config import Settings
from backend.utils.validators import validate_text_input

router = APIRouter(prefix="/detect", tags=["Text Detection"])


@router.post("/text", response_model=TextDetectionResponse)
async def detect_fake_news_text(
    payload: TextDetectionRequest,
    settings: Settings = Depends(get_app_settings),
    db: AnalysisDatabase = Depends(get_database),
    registry: ModelRegistry = Depends(get_model_registry),
) -> TextDetectionResponse:
    """Validate news headline/article, run TF-IDF or BERT inference, and persist history."""
    validated = validate_text_input(payload.headline, payload.article, settings)
    registry.require_available(payload.model_type)

    if payload.model_type == "bert":
        result = predict_with_bert(validated.combined_text, settings, registry)
    else:
        result = predict_with_tfidf(validated.combined_text, settings, registry)

    preview_source = validated.headline or validated.article
    input_preview = preview_source[:140] + ("..." if len(preview_source) > 140 else "")

    saved = db.save_analysis(
        modality="text",
        model_key=result["model_key"],
        model_version=result["model_version"],
        input_preview=input_preview,
        input_hash=validated.sha256,
        prediction=result["prediction"],
        confidence=result["confidence"],
        explanation={
            "probabilities": result["probabilities"],
            "influential_words": result["influential_words"],
            "explanation_summary": result["explanation_summary"],
            "char_count": validated.char_count,
            "word_count": validated.word_count,
        },
    )

    return TextDetectionResponse(
        analysis_id=saved["id"],
        prediction=result["prediction"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        model_key=result["model_key"],
        model_version=result["model_version"],
        influential_words=[WordInfluence(**item) for item in result["influential_words"]],
        explanation_summary=result["explanation_summary"],
        created_at=saved["created_at"],
    )
