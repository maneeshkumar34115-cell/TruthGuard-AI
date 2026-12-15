"""SQLite persistence service for TruthGuard AI verification history."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.utils.exceptions import RecordNotFoundError


class AnalysisDatabase:
    """Repository managing SQLite storage for text and image analysis results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required database tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analysis_history (
                    id TEXT PRIMARY KEY,
                    modality TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    model_version TEXT,
                    input_preview TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    explanation_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_analysis_history_created_at
                    ON analysis_history (created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_analysis_history_modality
                    ON analysis_history (modality, created_at DESC);
                """
            )

    def health_check(self) -> bool:
        """Verify database connectivity with a lightweight read query."""
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1;").fetchone()
            return True
        except sqlite3.Error:
            return False

    def save_analysis(
        self,
        *,
        modality: str,
        model_key: str,
        model_version: str | None,
        input_preview: str,
        input_hash: str,
        prediction: str,
        confidence: float,
        explanation: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist a verified model inference result and return the stored record."""
        record_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        explanation_json = json.dumps(explanation, ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_history (
                    id, modality, model_key, model_version,
                    input_preview, input_hash, prediction,
                    confidence, explanation_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    modality,
                    model_key,
                    model_version,
                    input_preview,
                    input_hash,
                    prediction,
                    float(confidence),
                    explanation_json,
                    created_at,
                ),
            )

        return {
            "id": record_id,
            "modality": modality,
            "model_key": model_key,
            "model_version": model_version,
            "input_preview": input_preview,
            "input_hash": input_hash,
            "prediction": prediction,
            "confidence": float(confidence),
            "explanation": explanation,
            "created_at": created_at,
        }

    def list_analyses(
        self,
        *,
        modality: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated analysis history records and total count."""
        with self._connect() as conn:
            if modality:
                total_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM analysis_history WHERE modality = ?",
                    (modality,),
                ).fetchone()
                rows = conn.execute(
                    """
                    SELECT * FROM analysis_history
                    WHERE modality = ?
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (modality, limit, offset),
                ).fetchall()
            else:
                total_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM analysis_history"
                ).fetchone()
                rows = conn.execute(
                    """
                    SELECT * FROM analysis_history
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()

        total = int(total_row["cnt"]) if total_row else 0
        return [self._row_to_dict(row) for row in rows], total

    def get_analysis(self, analysis_id: str) -> dict[str, Any]:
        """Fetch a single analysis history record or raise RecordNotFoundError."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_history WHERE id = ?",
                (analysis_id,),
            ).fetchone()

        if row is None:
            raise RecordNotFoundError(
                f"Analysis record '{analysis_id}' was not found.",
                details={"id": analysis_id},
            )
        return self._row_to_dict(row)

    def delete_analysis(self, analysis_id: str) -> None:
        """Delete an analysis history record or raise RecordNotFoundError."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM analysis_history WHERE id = ?",
                (analysis_id,),
            )
            if cursor.rowcount == 0:
                raise RecordNotFoundError(
                    f"Analysis record '{analysis_id}' was not found.",
                    details={"id": analysis_id},
                )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "modality": row["modality"],
            "model_key": row["model_key"],
            "model_version": row["model_version"],
            "input_preview": row["input_preview"],
            "input_hash": row["input_hash"],
            "prediction": row["prediction"],
            "confidence": row["confidence"],
            "explanation": json.loads(row["explanation_json"]),
            "created_at": row["created_at"],
        }
