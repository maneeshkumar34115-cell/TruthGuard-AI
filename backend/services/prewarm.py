"""Optional, selective startup pre-warming for trained detection models."""

import logging

from backend.services.model_registry import ModelRegistry
from backend.utils.config import Settings

logger = logging.getLogger("truthguard.prewarm")


def prewarm_configured_models(settings: Settings, registry: ModelRegistry) -> list[str]:
    """Load only models listed in PREWARM_MODELS that have verified artifacts on disk."""
    warmed: list[str] = []
    for key in settings.prewarm_models_list:
        try:
            status_info = registry.check_model(key)
        except KeyError:
            logger.warning("Skipping unknown prewarm model key '%s'.", key)
            continue

        if not status_info.available:
            logger.info("Skipping prewarm for unavailable model '%s'.", key)
            continue

        try:
            if key == "tfidf":
                from backend.services.text_tfidf_service import _load_tfidf_pipeline

                _load_tfidf_pipeline(status_info.artifact_path)
            elif key == "bert":
                from backend.services.text_bert_service import _load_bert_bundle

                _load_bert_bundle(status_info.artifact_path)
            elif key in {"image_ai_pytorch", "image_manipulation_pytorch"}:
                from backend.services.image_pytorch_service import _load_pytorch_checkpoint

                _load_pytorch_checkpoint(status_info.artifact_path)
            warmed.append(key)
            logger.info("Pre-warmed model '%s'.", key)
        except Exception as exc:
            logger.warning("Failed to pre-warm model '%s': %s", key, exc)

    return warmed
