"""Train and evaluate the TF-IDF + Logistic Regression fake news classifier."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from backend.utils.config import get_settings


def train_tfidf(
    data_dir: Path,
    model_path: Path,
    metadata_path: Path,
    max_features: int = 25000,
) -> dict:
    """Train TF-IDF + LogisticRegression on train.csv and evaluate on test.csv."""
    train_df = pd.read_csv(data_dir / "train.csv").dropna(subset=["combined_text", "label"])
    test_df = pd.read_csv(data_dir / "test.csv").dropna(subset=["combined_text", "label"])

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(train_df["combined_text"], train_df["label"].astype(int))

    y_true = test_df["label"].astype(int)
    y_pred = pipeline.predict(test_df["combined_text"])
    y_prob = pipeline.predict_proba(test_df["combined_text"])[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metadata = {
        "model_key": "tfidf",
        "model_version": "1.0.0",
        "trained_dataset": str(data_dir),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"TF-IDF model saved to {model_path} | Test metrics: {metrics}")
    return metadata


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train TF-IDF fake news detector.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.resolved_datasets_dir / "processed" / "text",
    )
    parser.add_argument("--max-features", type=int, default=25000)
    args = parser.parse_args()

    model_path = settings.resolved_models_dir / settings.tfidf_model_path
    metadata_path = settings.resolved_models_dir / settings.tfidf_metadata_path
    train_tfidf(args.data_dir, model_path, metadata_path, max_features=args.max_features)


if __name__ == "__main__":
    main()
