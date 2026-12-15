"""Fine-tune and evaluate a BERT/DistilBERT fake news classifier."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.utils.config import get_settings


class TextDataset(Dataset):
    """PyTorch Dataset wrapping tokenized news articles."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer: Any, max_len: int = 192) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def train_bert(
    data_dir: Path,
    model_dir: Path,
    metadata_path: Path,
    *,
    base_model: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_train_samples: int | None = None,
) -> dict:
    """Fine-tune a sequence classifier and save weights + evaluation metrics."""
    train_df = pd.read_csv(data_dir / "train.csv").dropna(subset=["combined_text", "label"])
    test_df = pd.read_csv(data_dir / "test.csv").dropna(subset=["combined_text", "label"])

    if max_train_samples:
        train_df = train_df.head(max_train_samples)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2)
    model.to(device)

    train_ds = TextDataset(
        train_df["combined_text"].tolist(),
        train_df["label"].astype(int).tolist(),
        tokenizer,
    )
    test_ds = TextDataset(
        test_df["combined_text"].tolist(),
        test_df["label"].astype(int).tolist(),
        tokenizer,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            optimizer.step()
            total_loss += float(outputs.loss.item())
        print(f"Epoch {epoch + 1}/{epochs} - avg loss: {total_loss / max(len(train_loader), 1):.4f}")

    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for batch in test_loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
            truths.extend(batch["labels"].tolist())

    metrics = {
        "accuracy": round(float(accuracy_score(truths, preds)), 4),
        "precision": round(float(precision_score(truths, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(truths, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(truths, preds, zero_division=0)), 4),
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    metadata = {
        "model_key": "bert",
        "model_version": "1.0.0",
        "base_model": base_model,
        "trained_dataset": str(data_dir),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"BERT model saved to {model_dir} | Test metrics: {metrics}")
    return metadata


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Fine-tune BERT fake news detector.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.resolved_datasets_dir / "processed" / "text",
    )
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=2000)
    args = parser.parse_args()

    model_dir = settings.resolved_models_dir / settings.bert_model_dir
    metadata_path = settings.resolved_models_dir / settings.bert_metadata_path
    train_bert(
        args.data_dir,
        model_dir,
        metadata_path,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
    )


if __name__ == "__main__":
    main()
