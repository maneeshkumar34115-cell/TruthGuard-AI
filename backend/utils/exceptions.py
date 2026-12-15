"""Custom domain exceptions and centralized FastAPI error handlers."""

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("truthguard.errors")


class TruthGuardError(Exception):
    """Base domain error producing a structured API error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "TRUTHGUARD_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class InputValidationError(TruthGuardError):
    """Raised when user-supplied text or parameters fail domain validation."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_ERROR",
            details=details,
        )


class UnsupportedMediaError(TruthGuardError):
    """Raised when an uploaded file has an unsupported format or spoofed content."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            error_code="UNSUPPORTED_MEDIA_TYPE",
            details=details,
        )


class PayloadTooLargeError(TruthGuardError):
    """Raised when an uploaded payload exceeds the configured byte limit."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="PAYLOAD_TOO_LARGE",
            details=details,
        )


class ModelUnavailableError(TruthGuardError):
    """Raised when a requested ML model is not trained, loaded, or valid."""

    def __init__(
        self,
        model_key: str,
        message: str,
        *,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="MODEL_UNAVAILABLE",
            details={"model": model_key, **(details or {})},
        )


class RecordNotFoundError(TruthGuardError):
    """Raised when a requested analysis history record does not exist."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="NOT_FOUND",
            details=details,
        )


def _error_payload(code: str, message: str, details: Any = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "error",
        "error": {
            "code": code,
            "message": message,
        },
    }
    if details is not None:
        payload["error"]["details"] = details
    return payload


def register_exception_handlers(app: FastAPI) -> None:
    """Attach standardized JSON error handlers to the FastAPI application."""

    @app.exception_handler(TruthGuardError)
    async def handle_domain_error(_request: Request, exc: TruthGuardError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(part) for part in err.get("loc", [])),
                "message": err.get("msg", "Invalid input."),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "REQUEST_VALIDATION_ERROR",
                "Request parameters failed validation.",
                errors,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload("HTTP_ERROR", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while processing %s", request.url.path, exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "INTERNAL_SERVER_ERROR",
                "An unexpected server error occurred.",
            ),
        )
