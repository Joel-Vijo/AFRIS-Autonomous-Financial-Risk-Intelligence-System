"""
Request logging middleware for FastAPI.
Logs incoming requests and their responses for audit and debugging.

Usage:
    from api.middleware.logging import LoggingMiddleware

    app.add_middleware(LoggingMiddleware, log_level="INFO")
"""
from __future__ import annotations

import time
from typing import Callable

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

log = structlog.get_logger(__name__)


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware that logs all incoming requests and responses.

    Adds timing information and log levels based on status code.
    """

    def __init__(self, app, log_level: str = "INFO"):
        super().__init__(app)
        self.log_level = log_level.upper()

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Response],
    ) -> Response:
        """Process request and log details."""
        # Record start time
        start_time = time.perf_counter()

        # Extract request info
        client_host = request.client.host if request.client else "unknown"
        method = request.method
        url = str(request.url)

        # Log start
        log.debug(
            "Request started",
            method=method,
            path=url,
            client=client_host,
        )

        try:
            # Process request
            response = await call_next(request)

            # Calculate duration
            duration_ms = (time.perf_counter() - start_time) * 1000

            # Add correlation ID if available
            correlation_id = request.headers.get("X-Correlation-ID", "-")

            # Log success
            if response.status_code >= 500:
                log.error(
                    "Request failed",
                    method=method,
                    path=url,
                    status=response.status_code,
                    duration_ms=round(duration_ms, 2),
                    client=client_host,
                    correlation_id=correlation_id,
                )
            elif response.status_code >= 400:
                log.warning(
                    "Client error",
                    method=method,
                    path=url,
                    status=response.status_code,
                    duration_ms=round(duration_ms, 2),
                    client=client_host,
                    correlation_id=correlation_id,
                )
            else:
                log.info(
                    "Request completed",
                    method=method,
                    path=url,
                    status=response.status_code,
                    duration_ms=round(duration_ms, 2),
                    client=client_host,
                    correlation_id=correlation_id,
                )

            return response

        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000
            log.error(
                "Request error",
                method=method,
                path=url,
                error=str(exc),
                duration_ms=round(duration_ms, 2),
                client=client_host,
                exc_info=True,
            )
            raise


def log_request(request: Request, response: Response, duration_ms: float) -> None:
    """
    Standalone function to log a request/response pair.
    Useful when not using middleware pattern.
    """
    client_host = request.client.host if request.client else "unknown"

    if response.status_code >= 500:
        log.error(
            "Request failed",
            method=request.method,
            path=str(request.url),
            status=response.status_code,
            duration_ms=round(duration_ms, 2),
            client=client_host,
        )
    elif response.status_code >= 400:
        log.warning(
            "Client error",
            method=request.method,
            path=str(request.url),
            status=response.status_code,
            duration_ms=round(duration_ms, 2),
            client=client_host,
        )
    else:
        log.info(
            "Request completed",
            method=request.method,
            path=str(request.url),
            status=response.status_code,
            duration_ms=round(duration_ms, 2),
            client=client_host,
        )