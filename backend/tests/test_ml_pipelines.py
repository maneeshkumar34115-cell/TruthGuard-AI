"""End-to-end tests for TF-IDF text pipeline and PyTorch image pipeline."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.services.image_pytorch_service import build_image_classifier
from backend.services.train_tfidf import train_tfidf
from backend.utils.config import Settings


def test_tfidf_training_and_text_detection_end_to_end(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "text_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [
        {"combined_text": "Official central bank quarterly inflation report published today", "label": 0},
        {"combined_text": "Parliament passed the annual infrastructure budget bill", "label": 0},
        {"combined_text": "University researchers publish peer reviewed climate study", "label": 0},
        {"combined_text": "SHOCKING secret miracle cure doctors hate you for knowing", "label": 1},
        {"combined_text": "BREAKING aliens landed and took over the capital city", "label": 1},
        {"combined_text": "Unbelievable conspiracy exposed share before deleted", "label": 1},
    ]
    pd.DataFrame(train_rows).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame(train_rows[:2] + train_rows[3:5]).to_csv(data_dir / "test.csv", index=False)

    model_path = test_settings.resolved_models_dir / test_settings.tfidf_model_path
    meta_path = test_settings.resolved_models_dir / test_settings.tfidf_metadata_path
    train_tfidf(data_dir, model_path, meta_path, max_features=500)

    resp = client.post(
        "/api/v1/detect/text",
        json={
            "headline": "SHOCKING secret miracle cure",
            "article": "Unbelievable conspiracy exposed share before deleted immediately",
            "model_type": "tfidf",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= body["confidence"] <= 100.0
    assert len(body["influential_words"]) > 0


def test_pytorch_ai_image_detection_end_to_end(
    client: TestClient,
    test_settings: Settings,
) -> None:
    model = build_image_classifier(num_classes=2)
    ckpt_path = test_settings.resolved_models_dir / test_settings.image_ai_model_path
    torch.save(
        {
            "state_dict": model.state_dict(),
            "task": "ai_generated",
            "class_names": ["REAL", "AI_GENERATED"],
            "input_size": 224,
            "model_version": "1.0.0",
        },
        ckpt_path,
    )

    buf = BytesIO()
    Image.new("RGB", (64, 64), color=(120, 180, 90)).save(buf, format="PNG")
    resp = client.post(
        "/api/v1/detect/image/ai-generated",
        files={"file": ("test.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["pipeline"] == "image_ai_generated"
    assert body["prediction"] in {"REAL", "AI_GENERATED"}
    assert 0.0 <= body["confidence"] <= 100.0
    assert body["explanation"]["gradcam_overlay_base64"].startswith("data:image/png;base64,")
    assert "forensic_signals" in body["explanation"]
