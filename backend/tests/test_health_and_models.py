"""Tests for health and model readiness endpoints."""

from fastapi.testclient import TestClient


def test_health_reports_database_ok_and_untrained_models_unavailable(
    client: TestClient,
) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "TruthGuard AI"
    assert body["database"] == "ok"

    expected_models = {
        "tfidf",
        "bert",
        "image_ai_pytorch",
        "image_manipulation_pytorch",
    }
    assert set(body["models"].keys()) == expected_models

    for model_key, status_info in body["models"].items():
        assert status_info["available"] is False, f"{model_key} should be unavailable"
        assert status_info["status"] == "unavailable"


def test_models_endpoint_separates_ai_generated_and_manipulated_pipelines(
    client: TestClient,
) -> None:
    response = client.get("/api/v1/models")
    assert response.status_code == 200

    models = response.json()["models"]
    assert models["image_ai_pytorch"]["modality"] == "image_ai_generated"
    assert models["image_ai_pytorch"]["labels"] == ["REAL", "AI_GENERATED"]

    assert models["image_manipulation_pytorch"]["modality"] == "image_manipulated"
    assert models["image_manipulation_pytorch"]["labels"] == ["AUTHENTIC", "MANIPULATED"]
