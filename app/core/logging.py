import logging
import time
import uuid
from typing import Callable

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("api")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Log one line per HTTP request for tracing and performance monitoring.


    Captures a request ID, method, path, response status, and latency.
    Adds the request ID to the response headers as `X-Request-ID`.
    """

    async def dispatch(self, request: Request, call_next: Callable):
        """
        Process an incoming request and log its lifecycle.


        Generates or propagates a request ID, measures request latency,
        logs failures and successful responses, and injects the request ID
        into the response headers.
        """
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
