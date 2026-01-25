import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("api")


@dataclass
class AppError(Exception):
    """
    Controlled application error with HTTP status and structured payload.

    Used to surface known failure cases to the client in a consistent format.
    """
    code: str
    message: str
    status_code: int = 400
    details: Optional[Dict[str, Any]] = None


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    """
    Convert an AppError into a JSON HTTP response.

    Preserves the error code, message, status code, and optional details.
    """
    payload: Dict[str, Any] = {"error": {"code": exc.code, "message": exc.message}}
    if exc.details:
        payload["error"]["details"] = exc.details
    return JSONResponse(status_code=exc.status_code, content=payload)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Handle unexpected exceptions in a safe and consistent way.

    Logs the full stack trace server-side and returns a generic 500 error
    without exposing internal details to the client.
    """
    logger.exception(
        "unhandled_exception path=%s request_id=%s",
        request.url.path,
        getattr(request.state, "request_id", None),
    )
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "Internal server error"}},
    )
