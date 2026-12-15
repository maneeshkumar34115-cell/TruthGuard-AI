"""Tests for SQLite persistence and /api/v1/history endpoints."""

from fastapi.testclient import TestClient

from backend.services.database import AnalysisDatabase


def test_history_crud_and_filtering(
    client: TestClient,
    test_db: AnalysisDatabase,
) -> None:
    text_rec = test_db.save_analysis(
        modality="text",
        model_key="tfidf",
        model_version="1.0.0",
        input_preview="Headline sample",
        input_hash="abc123",
        prediction="REAL",
        confidence=88.4,
        explanation={"influential_words": [{"word": "official", "weight": 0.42, "direction": "REAL"}]},
    )
    img_rec = test_db.save_analysis(
        modality="image_ai_generated",
        model_key="image_ai_pytorch",
        model_version="1.0.0",
        input_preview="sample.png",
        input_hash="def456",
        prediction="AI_GENERATED",
        confidence=91.2,
        explanation={"summary": "Spatial diffusion artifacts detected."},
    )

    list_all = client.get("/api/v1/history")
    assert list_all.status_code == 200
    assert list_all.json()["total"] == 2
    assert len(list_all.json()["items"]) == 2

    filtered = client.get("/api/v1/history", params={"modality": "image_ai_generated"})
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["id"] == img_rec["id"]

    single = client.get(f"/api/v1/history/{text_rec['id']}")
    assert single.status_code == 200
    assert single.json()["prediction"] == "REAL"

    deleted = client.delete(f"/api/v1/history/{text_rec['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted", "id": text_rec["id"]}

    missing = client.get(f"/api/v1/history/{text_rec['id']}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "NOT_FOUND"
