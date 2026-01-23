import logging
import time
import uuid
from typing import Callable

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("api")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs one line per request with:
    - request_id (for tracing)
    - method, path
    - status code
    - latency (ms)

    Adds `X-Request-ID` to the response.
    """

    async def dispatch(self, request: Request, call_next: Callable):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # logs stacktrace server-side
            logger.exception(
                "request_failed request_id=%s method=%s path=%s",
                request_id, request.method, request.url.path
            )
            raise

        latency_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "request_done request_id=%s method=%s path=%s status=%s latency_ms=%.1f",
            request_id, request.method, request.url.path, response.status_code, latency_ms
        )

        response.headers["x-request-id"] = request_id
        return response
