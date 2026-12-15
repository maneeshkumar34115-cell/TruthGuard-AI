"""TF-IDF + Logistic Regression inference and word-attribution service."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.services.model_registry import ModelRegistry
from backend.utils.config import Settings


@lru_cache(maxsize=2)
def _load_tfidf_pipeline(artifact_path: str) -> Any:
    return joblib.load(Path(artifact_path))


def predict_with_tfidf(
    combined_text: str,
    settings: Settings,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Run TF-IDF + LogisticRegression inference and compute exact token contributions."""
    status_info = registry.require_available("tfidf")
    pipeline = _load_tfidf_pipeline(status_info.artifact_path)

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]

    x_vec = vectorizer.transform([combined_text])
    probs = classifier.predict_proba(x_vec)[0]
    classes = list(classifier.classes_)

    real_idx = classes.index(0) if 0 in classes else 0
    fake_idx = classes.index(1) if 1 in classes else 1

    prob_real = float(probs[real_idx])
    prob_fake = float(probs[fake_idx])

    prediction = "FAKE" if prob_fake >= prob_real else "REAL"
    confidence = round(max(prob_real, prob_fake) * 100.0, 2)

    # Exact linear contribution: tfidf(token) * coef(token)
    # Positive coef pushes toward class 1 (FAKE), negative toward class 0 (REAL).
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    nonzero_indices = x_vec.nonzero()[1]

    contributions: list[dict[str, Any]] = []
    for idx in nonzero_indices:
        weight = float(x_vec[0, idx] * coefs[idx])
        if abs(weight) < 1e-5:
            continue
        contributions.append(
            {
                "word": str(feature_names[idx]),
                "weight": round(abs(weight), 4),
                "signed_weight": weight,
                "direction": "FAKE" if weight > 0 else "REAL",
            }
        )

    contributions.sort(key=lambda item: abs(item["signed_weight"]), reverse=True)
    top_words = [
        {
            "word": item["word"],
            "weight": item["weight"],
            "direction": item["direction"],
        }
        for item in contributions[:15]
    ]

    model_version = (
        status_info.metadata.get("model_version")
        if status_info.metadata
        else None
    )

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            "REAL": round(prob_real * 100.0, 2),
            "FAKE": round(prob_fake * 100.0, 2),
        },
        "model_key": "tfidf",
        "model_version": model_version,
        "influential_words": top_words,
        "explanation_summary": (
            f"TF-IDF linear classifier predicted {prediction} ({confidence:.2f}% confidence) "
            f"based on {len(top_words)} highest-impact n-gram features."
        ),
    }
