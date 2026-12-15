"""Model availability registry enforcing strict honest inference readiness."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.utils.config import Settings
from backend.utils.exceptions import ModelUnavailableError


@dataclass(frozen=True)
class ModelDefinition:
    """Static definition for a TruthGuard AI detection model slot."""

    key: str
    display_name: str
    modality: str
    task_description: str
    labels: tuple[str, ...]
    artifact_relative_path: str
    metadata_relative_path: str
    is_directory: bool = False


@dataclass(frozen=True)
class ModelStatus:
    """Live runtime availability and metadata status for a model slot."""

    key: str
    display_name: str
    modality: str
    task_description: str
    labels: tuple[str, ...]
    available: bool
    status: str
    reason: str
    artifact_path: str
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize model status for API responses."""
        return {
            "key": self.key,
            "display_name": self.display_name,
            "modality": self.modality,
            "task_description": self.task_description,
            "labels": list(self.labels),
            "available": self.available,
            "status": self.status,
            "reason": self.reason,
            "artifact_path": self.artifact_path,
            "metadata": self.metadata,
        }


class ModelRegistry:
    """Inspects trained model artifacts on disk and blocks unbacked predictions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._definitions: dict[str, ModelDefinition] = {
            "tfidf": ModelDefinition(
                key="tfidf",
                display_name="TF-IDF + Scikit-learn Text Classifier",
                modality="text",
                task_description="Classifies news headlines and articles as REAL or FAKE using TF-IDF n-grams.",
                labels=("REAL", "FAKE"),
                artifact_relative_path=settings.tfidf_model_path,
                metadata_relative_path=settings.tfidf_metadata_path,
                is_directory=False,
            ),
            "bert": ModelDefinition(
                key="bert",
                display_name="BERT Fine-Tuned Text Classifier",
                modality="text",
                task_description="Contextual transformer model for news headline and article REAL vs FAKE classification.",
                labels=("REAL", "FAKE"),
                artifact_relative_path=settings.bert_model_dir,
                metadata_relative_path=settings.bert_metadata_path,
                is_directory=True,
            ),
            "image_ai_pytorch": ModelDefinition(
                key="image_ai_pytorch",
                display_name="PyTorch AI-Generated Image Detector",
                modality="image_ai_generated",
                task_description="Separate CIFAKE-trained pipeline detecting REAL vs AI_GENERATED images.",
                labels=("REAL", "AI_GENERATED"),
                artifact_relative_path=settings.image_ai_model_path,
                metadata_relative_path=settings.image_ai_metadata_path,
                is_directory=False,
            ),
            "image_manipulation_pytorch": ModelDefinition(
                key="image_manipulation_pytorch",
                display_name="PyTorch Image Manipulation Detector",
                modality="image_manipulated",
                task_description="Separate tampering pipeline detecting AUTHENTIC vs MANIPULATED images.",
                labels=("AUTHENTIC", "MANIPULATED"),
                artifact_relative_path=settings.image_manipulation_model_path,
                metadata_relative_path=settings.image_manipulation_metadata_path,
                is_directory=False,
            ),
        }

    def list_keys(self) -> list[str]:
        """Return registered model keys in display order."""
        return list(self._definitions.keys())

    def check_model(self, model_key: str) -> ModelStatus:
        """Inspect artifact and metadata files on disk for a registered model."""
        if model_key not in self._definitions:
            raise KeyError(f"Unknown model key: {model_key}")

        definition = self._definitions[model_key]
        models_dir = self.settings.resolved_models_dir
        artifact_path = models_dir / definition.artifact_relative_path
        metadata_path = models_dir / definition.metadata_relative_path

        available, reason = self._verify_artifact(artifact_path, definition.is_directory)
        metadata = self._load_metadata(metadata_path) if available else None

        return ModelStatus(
            key=definition.key,
            display_name=definition.display_name,
            modality=definition.modality,
            task_description=definition.task_description,
            labels=definition.labels,
            available=available,
            status="available" if available else "unavailable",
            reason=reason,
            artifact_path=str(artifact_path),
            metadata=metadata,
        )

    def list_statuses(self) -> dict[str, ModelStatus]:
        """Return availability statuses for every registered model."""
        return {key: self.check_model(key) for key in self._definitions}

    def require_available(self, model_key: str) -> ModelStatus:
        """Return ModelStatus if ready, or raise ModelUnavailableError (HTTP 503)."""
        status_info = self.check_model(model_key)
        if not status_info.available:
            raise ModelUnavailableError(
                model_key=model_key,
                message=(
                    f"Detection unavailable: '{status_info.display_name}' is not trained "
                    f"or unavailable ({status_info.reason})."
                ),
                details={
                    "modality": status_info.modality,
                    "reason": status_info.reason,
                    "expected_artifact": status_info.artifact_path,
                },
            )
        return status_info

    @staticmethod
    def _verify_artifact(path: Path, is_directory: bool) -> tuple[bool, str]:
        if not path.exists():
            return False, "Trained model artifact not found on disk."

        if is_directory:
            if not path.is_dir():
                return False, "Expected model directory path, found a file instead."
            config_file = path / "config.json"
            weight_candidates = (
                path / "model.safetensors",
                path / "pytorch_model.bin",
            )
            has_weights = any(w.is_file() and w.stat().st_size > 0 for w in weight_candidates)
            if not config_file.is_file() or not has_weights:
                return False, "BERT model directory is missing config.json or trained weights."
            return True, "Trained model directory verified."

        if not path.is_file():
            return False, "Expected model file path, found a directory instead."
        if path.stat().st_size == 0:
            return False, "Model artifact file is empty."
        return True, "Trained model artifact verified."

    @staticmethod
    def _load_metadata(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None
