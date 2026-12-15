"""Verification history retrieval and management endpoints."""

from typing import Literal

from fastapi import APIRouter, Depends, Query

from backend.dependencies import get_database
from backend.schemas import (
    AnalysisRecordResponse,
    DeleteHistoryResponse,
    HistoryListResponse,
)
from backend.services.database import AnalysisDatabase

router = APIRouter(prefix="/history", tags=["Analysis History"])


@router.get("", response_model=HistoryListResponse)
async def list_history(
    modality: Literal["text", "image_ai_generated", "image_manipulated"] | None = Query(
        default=None,
        description="Optional filter by analysis modality.",
    ),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AnalysisDatabase = Depends(get_database),
) -> HistoryListResponse:
    """List paginated verification records stored in SQLite."""
    items, total = db.list_analyses(modality=modality, limit=limit, offset=offset)
    return HistoryListResponse(
        items=[AnalysisRecordResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{analysis_id}", response_model=AnalysisRecordResponse)
async def get_history_item(
    analysis_id: str,
    db: AnalysisDatabase = Depends(get_database),
) -> AnalysisRecordResponse:
    """Retrieve a single analysis history record by ID."""
    record = db.get_analysis(analysis_id)
    return AnalysisRecordResponse(**record)


@router.delete("/{analysis_id}", response_model=DeleteHistoryResponse)
async def delete_history_item(
    analysis_id: str,
    db: AnalysisDatabase = Depends(get_database),
) -> DeleteHistoryResponse:
    """Delete an analysis history record by ID."""
    db.delete_analysis(analysis_id)
    return DeleteHistoryResponse(status="deleted", id=analysis_id)
