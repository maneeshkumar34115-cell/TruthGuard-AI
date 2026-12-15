"""Image-based detection endpoints separating AI-generated and manipulated pipelines."""

from typing import Literal

from fastapi import APIRouter, Depends, File, UploadFile

from backend.dependencies import get_app_settings, get_database, get_model_registry
from backend.schemas import ImageDetectionResponse
from backend.services.database import AnalysisDatabase
from backend.services.image_pytorch_service import predict_image_with_pytorch
from backend.services.model_registry import ModelRegistry
from backend.utils.config import Settings
from backend.utils.exceptions import PayloadTooLargeError
from backend.utils.validators import ValidatedImage, validate_image_bytes

router = APIRouter(prefix="/detect/image", tags=["Image Detection"])


async def _read_and_validate_upload(
    file: UploadFile,
    settings: Settings,
) -> tuple[bytes, ValidatedImage]:
    """Stream upload safely with an upper byte bound and validate magic bytes."""
    max_bytes = settings.max_image_size_bytes
    chunks: list[bytes] = []
    total_read = 0

    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise PayloadTooLargeError(
                f"Image exceeds maximum allowed size of {settings.max_image_size_mb} MB.",
                details={"max_size_bytes": max_bytes},
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    validated = validate_image_bytes(
        raw_bytes,
        filename=file.filename,
        content_type=file.content_type,
        settings=settings,
    )
    return raw_bytes, validated


async def _run_image_pipeline(
    *,
    file: UploadFile,
    pipeline: Literal["image_ai_generated", "image_manipulated"],
    model_key: str,
    settings: Settings,
    db: AnalysisDatabase,
    registry: ModelRegistry,
) -> ImageDetectionResponse:
    raw_bytes, validated = await _read_and_validate_upload(file, settings)
    registry.require_available(model_key)

    result = predict_image_with_pytorch(raw_bytes, model_key, registry)
    image_metadata = {
        "filename": validated.filename,
        "format": validated.pil_format,
        "width": validated.width,
        "height": validated.height,
        "size_bytes": validated.size_bytes,
        "sha256": validated.sha256,
    }

    saved = db.save_analysis(
        modality=pipeline,
        model_key=result["model_key"],
        model_version=result["model_version"],
        input_preview=validated.filename,
        input_hash=validated.sha256,
        prediction=result["prediction"],
        confidence=result["confidence"],
        explanation={
            "probabilities": result["probabilities"],
            "image_metadata": image_metadata,
            "summary": result["explanation"]["summary"],
            "forensic_signals": result["explanation"]["forensic_signals"],
        },
    )

    return ImageDetectionResponse(
        analysis_id=saved["id"],
        pipeline=pipeline,
        prediction=result["prediction"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        model_key=result["model_key"],
        model_version=result["model_version"],
        image_metadata=image_metadata,
        explanation=result["explanation"],
        created_at=saved["created_at"],
    )


@router.post("/ai-generated", response_model=ImageDetectionResponse)
async def detect_ai_generated_image(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    db: AnalysisDatabase = Depends(get_database),
    registry: ModelRegistry = Depends(get_model_registry),
) -> ImageDetectionResponse:
    """Detect whether an image is REAL vs AI_GENERATED (separate CIFAKE pipeline)."""
    return await _run_image_pipeline(
        file=file,
        pipeline="image_ai_generated",
        model_key="image_ai_pytorch",
        settings=settings,
        db=db,
        registry=registry,
    )


@router.post("/manipulated", response_model=ImageDetectionResponse)
async def detect_manipulated_image(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    db: AnalysisDatabase = Depends(get_database),
    registry: ModelRegistry = Depends(get_model_registry),
) -> ImageDetectionResponse:
    """Detect whether an image is AUTHENTIC vs MANIPULATED (separate tampering pipeline)."""
    return await _run_image_pipeline(
        file=file,
        pipeline="image_manipulated",
        model_key="image_manipulation_pytorch",
        settings=settings,
        db=db,
        registry=registry,
    )
