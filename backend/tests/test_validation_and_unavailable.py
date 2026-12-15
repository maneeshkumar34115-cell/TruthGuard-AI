"""Tests for strict input validation and honest 503 responses when models are missing."""

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image


def _make_image_bytes(pil_format: str, size: tuple[int, int] = (64, 64)) -> bytes:
    buf = BytesIO()
    img = Image.new("RGB", size, color=(42, 128, 210))
    img.save(buf, format=pil_format)
    return buf.getvalue()


def test_text_validation_rejects_empty_short_and_punctuation_inputs(
    client: TestClient,
) -> None:
    empty_resp = client.post(
        "/api/v1/detect/text",
        json={"headline": "   ", "article": "", "model_type": "tfidf"},
    )
    assert empty_resp.status_code == 422
    assert empty_resp.json()["error"]["code"] == "VALIDATION_ERROR"

    short_resp = client.post(
        "/api/v1/detect/text",
        json={"headline": "Too short", "article": "", "model_type": "tfidf"},
    )
    assert short_resp.status_code == 422
    assert short_resp.json()["error"]["code"] == "VALIDATION_ERROR"

    punct_resp = client.post(
        "/api/v1/detect/text",
        json={"headline": "", "article": "!!!! ???? ---- !!!! ????", "model_type": "tfidf"},
    )
    assert punct_resp.status_code == 422
    assert punct_resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_text_detection_returns_503_when_models_are_not_trained(
    client: TestClient,
) -> None:
    payload = {
        "headline": "Central bank announces updated interest rate guidance",
        "article": (
            "Officials released the quarterly policy report today outlining "
            "inflation projections and banking liquidity measures."
        ),
    }

    for model_type in ("tfidf", "bert"):
        resp = client.post(
            "/api/v1/detect/text",
            json={**payload, "model_type": model_type},
        )
        assert resp.status_code == 503
        body = resp.json()
        assert body["error"]["code"] == "MODEL_UNAVAILABLE"
        assert body["error"]["details"]["model"] == model_type


def test_image_validation_blocks_unsupported_spoofed_mismatched_and_tiny_files(
    client: TestClient,
) -> None:
    # Unsupported extension
    gif_resp = client.post(
        "/api/v1/detect/image/ai-generated",
        files={"file": ("anim.gif", b"GIF89a...", "image/gif")},
    )
    assert gif_resp.status_code == 415
    assert gif_resp.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

    # Spoofed text bytes with .png extension
    spoof_resp = client.post(
        "/api/v1/detect/image/ai-generated",
        files={"file": ("fake.png", b"this is plain text not png", "image/png")},
    )
    assert spoof_resp.status_code == 415
    assert spoof_resp.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

    # Valid PNG bytes disguised with .jpg extension
    png_bytes = _make_image_bytes("PNG")
    mismatch_resp = client.post(
        "/api/v1/detect/image/manipulated",
        files={"file": ("photo.jpg", png_bytes, "image/jpeg")},
    )
    assert mismatch_resp.status_code == 415
    assert mismatch_resp.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

    # Too small image (<16x16)
    tiny_png = _make_image_bytes("PNG", size=(8, 8))
    tiny_resp = client.post(
        "/api/v1/detect/image/ai-generated",
        files={"file": ("tiny.png", tiny_png, "image/png")},
    )
    assert tiny_resp.status_code == 422
    assert tiny_resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_image_validation_rejects_oversized_upload(client: TestClient) -> None:
    oversized = b"\x89PNG\r\n\x1a\n" + (b"0" * (1024 * 1024 + 64))
    resp = client.post(
        "/api/v1/detect/image/ai-generated",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_valid_images_return_503_when_pytorch_models_are_untrained(
    client: TestClient,
) -> None:
    samples = [
        ("sample.jpg", _make_image_bytes("JPEG"), "image/jpeg"),
        ("sample.jpeg", _make_image_bytes("JPEG"), "image/jpeg"),
        ("sample.png", _make_image_bytes("PNG"), "image/png"),
        ("sample.webp", _make_image_bytes("WEBP"), "image/webp"),
    ]
    endpoints = [
        ("/api/v1/detect/image/ai-generated", "image_ai_pytorch"),
        ("/api/v1/detect/image/manipulated", "image_manipulation_pytorch"),
    ]

    for endpoint, expected_model in endpoints:
        for filename, data, mime in samples:
            resp = client.post(
                endpoint,
                files={"file": (filename, data, mime)},
            )
            assert resp.status_code == 503
            body = resp.json()
            assert body["error"]["code"] == "MODEL_UNAVAILABLE"
            assert body["error"]["details"]["model"] == expected_model
