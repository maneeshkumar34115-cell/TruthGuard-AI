"""BERT sequence classification inference and gradient-based word attribution."""

from functools import lru_cache
from typing import Any

from backend.services.model_registry import ModelRegistry
from backend.utils.config import Settings


@lru_cache(maxsize=1)
def _load_bert_bundle(model_dir: str) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_with_bert(
    combined_text: str,
    settings: Settings,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Run fine-tuned BERT inference and aggregate subword gradient attributions."""
    import torch

    status_info = registry.require_available("bert")
    tokenizer, model, device = _load_bert_bundle(status_info.artifact_path)

    encoded = tokenizer(
        combined_text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=False,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    embeddings = model.get_input_embeddings()(input_ids)
    embeddings.retain_grad()

    outputs = model(inputs_embeds=embeddings, attention_mask=attention_mask)
    logits = outputs.logits[0]
    probs = torch.softmax(logits, dim=-1)

    prob_real = float(probs[0].item())
    prob_fake = float(probs[1].item())
    pred_idx = 1 if prob_fake >= prob_real else 0
    prediction = "FAKE" if pred_idx == 1 else "REAL"
    confidence = round(max(prob_real, prob_fake) * 100.0, 2)

    # Backpropagate predicted class logit to input embeddings for token saliency
    model.zero_grad()
    logits[pred_idx].backward()

    grads = embeddings.grad[0]
    token_scores = torch.norm(grads * embeddings[0], dim=-1).detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].detach().cpu().tolist())

    # Merge WordPiece subwords (##...) into whole words, skipping special tokens
    special_tokens = set(tokenizer.all_special_tokens)
    word_scores: dict[str, float] = {}
    current_word = ""
    current_score = 0.0

    for tok, score in zip(tokens, token_scores):
        if tok in special_tokens:
            continue
        if tok.startswith("##"):
            current_word += tok[2:]
            current_score += float(score)
        else:
            if current_word and len(current_word) > 1 and current_word.isalnum():
                word_scores[current_word] = max(word_scores.get(current_word, 0.0), current_score)
            current_word = tok
            current_score = float(score)

    if current_word and len(current_word) > 1 and current_word.isalnum():
        word_scores[current_word] = max(word_scores.get(current_word, 0.0), current_score)

    sorted_words = sorted(word_scores.items(), key=lambda kv: kv[1], reverse=True)[:15]
    max_score = sorted_words[0][1] if sorted_words else 1.0
    influential_words = [
        {
            "word": word,
            "weight": round(score / (max_score or 1.0), 4),
            "direction": prediction,
        }
        for word, score in sorted_words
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
        "model_key": "bert",
        "model_version": model_version,
        "influential_words": influential_words,
        "explanation_summary": (
            f"BERT transformer predicted {prediction} ({confidence:.2f}% confidence) "
            f"with gradient-based token saliency across {len(influential_words)} key terms."
        ),
    }
