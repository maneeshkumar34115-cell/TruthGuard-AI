"""PyTorch image forensics inference, Grad-CAM attribution, and forensic signals."""

import base64
from functools import lru_cache
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from backend.services.model_registry import ModelRegistry

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_classifier(num_classes: int = 2) -> Any:
    """Create the ResNet-18 classifier architecture used by both image pipelines."""
    import torch.nn as nn
    from torchvision import models

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@lru_cache(maxsize=4)
def _load_pytorch_checkpoint(checkpoint_path: str) -> tuple[Any, dict[str, Any], Any]:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names", ["REAL", "AI_GENERATED"])
    model = build_image_classifier(num_classes=len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt, device


def _extract_forensic_signals(pil_img: Image.Image) -> dict[str, Any]:
    """Compute deterministic EXIF and high-frequency residual indicators."""
    exif_present = False
    software_tag = None
    try:
        exif = pil_img.getexif()
        if exif and len(exif) > 0:
            exif_present = True
            raw_sw = exif.get(305)
            if raw_sw:
                software_tag = str(raw_sw)[:80]
    except Exception:
        exif_present = False

    rgb = pil_img.convert("RGB")
    blurred = rgb.filter(ImageFilter.GaussianBlur(radius=1.5))
    orig_arr = np.asarray(rgb, dtype=np.float32)
    blur_arr = np.asarray(blurred, dtype=np.float32)
    residual = np.abs(orig_arr - blur_arr)
    high_freq_mean = round(float(np.mean(residual)), 3)

    return {
        "exif_metadata_present": exif_present,
        "exif_software_tag": software_tag,
        "high_frequency_residual_mean": high_freq_mean,
    }


def _compute_gradcam_overlay(
    model: Any,
    input_tensor: Any,
    pil_img: Image.Image,
    target_class: int,
    input_size: int = 224,
) -> str:
    """Generate a base64 PNG Grad-CAM heatmap overlay for the target class."""
    activations: list[Any] = []
    gradients: list[Any] = []

    target_layer = model.layer4[-1]
    fwd_handle = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    bwd_handle = target_layer.register_full_backward_hook(
        lambda _m, _gi, gout: gradients.append(gout[0])
    )

    try:
        model.zero_grad()
        logits = model(input_tensor)
        score = logits[0, target_class]
        score.backward()

        act = activations[0][0].detach().cpu().numpy()
        grad = gradients[0][0].detach().cpu().numpy()
        weights = np.mean(grad, axis=(1, 2))

        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam /= cam.max()

        cam_img = Image.fromarray(np.uint8(cam * 255)).resize(
            (input_size, input_size), Image.Resampling.BILINEAR
        )
        cam_arr = np.asarray(cam_img, dtype=np.float32) / 255.0

        base_rgb = np.asarray(
            pil_img.convert("RGB").resize((input_size, input_size)),
            dtype=np.float32,
        )
        heat = np.zeros_like(base_rgb)
        heat[..., 0] = 255.0 * cam_arr
        heat[..., 1] = 140.0 * (cam_arr ** 1.5)

        alpha = 0.45 * cam_arr[..., None]
        blended = np.clip((1.0 - alpha) * base_rgb + alpha * heat, 0, 255).astype(np.uint8)
        out_buf = BytesIO()
        Image.fromarray(blended).save(out_buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(out_buf.getvalue()).decode("ascii")
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def predict_image_with_pytorch(
    raw_bytes: bytes,
    model_key: str,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Run trained PyTorch image forensics inference and Grad-CAM explanation."""
    import torch
    from torchvision import transforms

    status_info = registry.require_available(model_key)
    model, ckpt, device = _load_pytorch_checkpoint(status_info.artifact_path)

    class_names: list[str] = ckpt.get("class_names", list(status_info.labels))
    input_size = int(ckpt.get("input_size", 224))
    model_version = ckpt.get("model_version") or (
        status_info.metadata.get("model_version") if status_info.metadata else None
    )

    preprocess = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )

    with Image.open(BytesIO(raw_bytes)) as img:
        forensics = _extract_forensic_signals(img)
        rgb_img = img.convert("RGB")
        tensor = preprocess(rgb_img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits[0], dim=-1).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        prediction = str(class_names[pred_idx])
        confidence = round(float(probs[pred_idx]) * 100.0, 2)
        probabilities = {
            str(name): round(float(probs[i]) * 100.0, 2)
            for i, name in enumerate(class_names)
        }

        gradcam_overlay = _compute_gradcam_overlay(
            model,
            tensor.clone().detach().requires_grad_(True),
            rgb_img,
            target_class=pred_idx,
            input_size=input_size,
        )

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
        "model_key": model_key,
        "model_version": model_version,
        "explanation": {
            "summary": (
                f"PyTorch classifier predicted {prediction} ({confidence:.2f}% confidence). "
                "Grad-CAM highlights the spatial regions with highest decision weight."
            ),
            "forensic_signals": forensics,
            "gradcam_overlay_base64": gradcam_overlay,
        },
    }
