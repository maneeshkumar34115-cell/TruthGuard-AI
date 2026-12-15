"""Train and evaluate separated PyTorch image forensics classifiers.

Supports:
- `--task ai_generated` (CIFAKE: REAL vs AI_GENERATED)
- `--task manipulated` (Separate tampering dataset: AUTHENTIC vs MANIPULATED)
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from backend.services.image_pytorch_service import _IMAGENET_MEAN, _IMAGENET_STD
from backend.utils.config import get_settings


def train_image_model(
    *,
    task: str,
    data_dir: Path,
    model_path: Path,
    metadata_path: Path,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-4,
    input_size: int = 224,
) -> dict:
    """Fine-tune ResNet-18 on train/val/test folders and save checkpoint + metrics."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)

    # Map folder names to canonical API labels
    if task == "ai_generated":
        canonical = {"real": "REAL", "ai_generated": "AI_GENERATED"}
    else:
        canonical = {"authentic": "AUTHENTIC", "manipulated": "MANIPULATED"}
    class_names = [canonical.get(c.lower(), c.upper()) for c in train_ds.classes]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.to(device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
        print(f"Epoch {epoch + 1}/{epochs} - loss: {running_loss / max(len(train_loader), 1):.4f}")

    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            logits = model(imgs.to(device))
            preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
            truths.extend(labels.tolist())

    metrics = {
        "accuracy": round(float(accuracy_score(truths, preds)), 4),
        "precision": round(float(precision_score(truths, preds, average="binary", zero_division=0)), 4),
        "recall": round(float(recall_score(truths, preds, average="binary", zero_division=0)), 4),
        "f1": round(float(f1_score(truths, preds, average="binary", zero_division=0)), 4),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "task": task,
            "class_names": class_names,
            "input_size": input_size,
            "model_version": "1.0.0",
        },
        model_path,
    )

    metadata = {
        "model_key": "image_ai_pytorch" if task == "ai_generated" else "image_manipulation_pytorch",
        "task": task,
        "model_version": "1.0.0",
        "class_names": class_names,
        "trained_dataset": str(data_dir),
        "train_samples": len(train_ds),
        "test_samples": len(test_ds),
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {task} model to {model_path} | Test metrics: {metrics}")
    return metadata


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train PyTorch image forensics model.")
    parser.add_argument("--task", choices=["ai_generated", "manipulated"], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    data_dir = settings.resolved_datasets_dir / "images" / args.task
    if args.task == "ai_generated":
        model_path = settings.resolved_models_dir / settings.image_ai_model_path
        meta_path = settings.resolved_models_dir / settings.image_ai_metadata_path
    else:
        model_path = settings.resolved_models_dir / settings.image_manipulation_model_path
        meta_path = settings.resolved_models_dir / settings.image_manipulation_metadata_path

    train_image_model(
        task=args.task,
        data_dir=data_dir,
        model_path=model_path,
        metadata_path=meta_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
