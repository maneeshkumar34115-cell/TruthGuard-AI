"""Input validation and sanitization helpers for text and uploaded images."""

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from backend.utils.config import Settings
from backend.utils.exceptions import (
    InputValidationError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_EXT_TO_PIL_FORMAT = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "webp": "WEBP",
}

_ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}


@dataclass(frozen=True)
class ValidatedText:
    """Normalized and validated text input metadata."""

    headline: str
    article: str
    combined_text: str
    char_count: int
    word_count: int
    sha256: str


@dataclass(frozen=True)
class ValidatedImage:
    """Verified image metadata extracted from validated upload bytes."""

    filename: str
    extension: str
    pil_format: str
    width: int
    height: int
    mode: str
    size_bytes: int
    sha256: str


def sanitize_text(value: str | None) -> str:
    """Strip unsafe control characters and collapse redundant whitespace."""
    if not value:
        return ""
    cleaned = value.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def validate_text_input(
    headline: str | None,
    article: str | None,
    settings: Settings,
) -> ValidatedText:
    """Validate headline and article contents against configured bounds."""
    clean_headline = sanitize_text(headline)
    clean_article = sanitize_text(article)

    if not clean_headline and not clean_article:
        raise InputValidationError(
            "Please enter a news headline or article body to analyze."
        )

    if len(clean_headline) > settings.max_headline_chars:
        raise InputValidationError(
            f"Headline exceeds maximum length of {settings.max_headline_chars} characters.",
            details={"field": "headline", "max_chars": settings.max_headline_chars},
        )

    if len(clean_article) > settings.max_article_chars:
        raise InputValidationError(
            f"Article exceeds maximum length of {settings.max_article_chars} characters.",
            details={"field": "article", "max_chars": settings.max_article_chars},
        )

    combined = "\n\n".join(part for part in (clean_headline, clean_article) if part)
    if len(combined) < settings.min_text_chars:
        raise InputValidationError(
            f"Input text must be at least {settings.min_text_chars} characters long.",
            details={"min_chars": settings.min_text_chars, "actual_chars": len(combined)},
        )

    words = _WORD_TOKEN_RE.findall(combined)
    if len(words) < 3:
        raise InputValidationError(
            "Input text must contain at least 3 meaningful alphanumeric words."
        )

    digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    return ValidatedText(
        headline=clean_headline,
        article=clean_article,
        combined_text=combined,
        char_count=len(combined),
        word_count=len(words),
        sha256=digest,
    )


def validate_image_bytes(
    raw_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
) -> ValidatedImage:
    """Validate uploaded image size, extension, MIME type, magic bytes, and pixel bounds."""
    safe_name = Path(filename or "upload").name
    ext = Path(safe_name).suffix.lower().lstrip(".")

    if ext not in settings.allowed_image_extensions_set:
        allowed = ", ".join(sorted(settings.allowed_image_extensions_set)).upper()
        raise UnsupportedMediaError(
            f"Unsupported image extension '.{ext or 'none'}'. Allowed formats: {allowed}.",
            details={"allowed_extensions": sorted(settings.allowed_image_extensions_set)},
        )

    if content_type:
        normalized_mime = content_type.split(";")[0].strip().lower()
        if normalized_mime not in _ALLOWED_MIME_TYPES:
            raise UnsupportedMediaError(
                f"Unsupported media content type '{normalized_mime}'.",
                details={"content_type": normalized_mime},
            )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise InputValidationError("Uploaded image file is empty.")

    if size_bytes > settings.max_image_size_bytes:
        raise PayloadTooLargeError(
            f"Image exceeds maximum allowed size of {settings.max_image_size_mb} MB.",
            details={
                "max_size_bytes": settings.max_image_size_bytes,
                "actual_size_bytes": size_bytes,
            },
        )

    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    try:
        with Image.open(BytesIO(raw_bytes)) as img_verify:
            img_verify.verify()

        with Image.open(BytesIO(raw_bytes)) as img:
            pil_format = (img.format or "").upper()
            width, height = img.size
            mode = img.mode
    except Image.DecompressionBombError as exc:
        raise PayloadTooLargeError(
            "Image resolution exceeds maximum allowed pixel limit.",
            details={"max_pixels": settings.max_image_pixels},
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedMediaError(
            "Uploaded file is corrupted or does not contain valid image data."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels

    expected_format = _EXT_TO_PIL_FORMAT.get(ext)
    if pil_format not in {"JPEG", "PNG", "WEBP"} or (
        expected_format and pil_format != expected_format
    ):
        raise UnsupportedMediaError(
            f"File content format '{pil_format or 'UNKNOWN'}' does not match extension '.{ext}'.",
            details={"detected_format": pil_format, "extension": ext},
        )

    if width < 16 or height < 16:
        raise InputValidationError(
            "Image dimensions are too small for analysis (minimum 16x16 pixels).",
            details={"width": width, "height": height},
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return ValidatedImage(
        filename=safe_name,
        extension=ext,
        pil_format=pil_format,
        width=width,
        height=height,
        mode=mode,
        size_bytes=size_bytes,
        sha256=digest,
    )
