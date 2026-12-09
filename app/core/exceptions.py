"""Domain exceptions and their HTTP mapping.

Services raise these; the handlers registered in ``main`` convert them to
clean JSON responses so raw stack traces / provider errors never reach clients.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for expected, client-facing errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ValidationFailedError(AppError):
    status_code = 400
    code = "validation_error"


class UnsupportedFileTypeError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class EmptyDocumentError(AppError):
    status_code = 422
    code = "empty_document"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class RateLimitError(AppError):
    """The LLM / embedding provider rejected the call for quota reasons."""

    status_code = 429
    code = "rate_limited"


class ExternalServiceError(AppError):
    """A dependency (LLM, Redis, Qdrant, DB) failed."""

    status_code = 503
    code = "service_unavailable"


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Internal server error."}},
        )
