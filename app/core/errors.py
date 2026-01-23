import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("api")


@dataclass
class AppError(Exception):
    """
    A controlled error you raise from your code when you want to return
    a known HTTP status + error payload.
    """
    code: str
    message: str
    status_code: int = 400
    details: Optional[Dict[str, Any]] = None


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    payload: Dict[str, Any] = {"error": {"code": exc.code, "message": exc.message}}
    if exc.details:
        payload["error"]["details"] = exc.details
    return JSONResponse(status_code=exc.status_code, content=payload)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Log full stack trace, but don't expose it to the client.
    logger.exception(
        "unhandled_exception path=%s request_id=%s",
        request.url.path,
        getattr(request.state, "request_id", None),
    )
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "Internal server error"}},
    )
