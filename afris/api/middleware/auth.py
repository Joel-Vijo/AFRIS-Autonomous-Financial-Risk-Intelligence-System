"""
FastAPI middleware for API key authentication.
Validates incoming requests against configured allowed API keys.

Usage:
    from api.middleware.auth import api_key_auth
    from fastapi import Depends

    @app.get("/protected")
    def protected_endpoint(api_key: str = Depends(api_key_auth)):
        return {"message": "Valid API key"}
"""
from __future__ import annotations

from typing import Optional

from fastapi import Header, HTTPException, Request, status


async def api_key_auth(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
) -> str:
    """
    FastAPI dependency that validates the X-API-Key header or Authorization header.

    Accepts either:
      - X-API-Key header: X-API-Key: <api_key>
      - Bearer token in Authorization: Authorization: Bearer <api_key>

    Raises:
        HTTPException(401) if no API key provided or key is invalid

    Returns:
        The validated API key string
    """
    from core.config import settings

    # Get the API key from either header
    api_key: Optional[str] = None

    if x_api_key:
        api_key = x_api_key
    elif authorization:
        # Handle "Bearer <token>" format
        if authorization.startswith("Bearer "):
            api_key = authorization[7:]
        else:
            # Handle "Basic" or other auth formats - not supported
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authorization format. Use 'Bearer <api_key>' or 'X-API-Key' header",
                headers={"WWW-Authenticate": "Bearer"},
            )

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required. Provide 'X-API-Key' header or 'Authorization: Bearer <api_key>'",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Validate against allowed keys
    if api_key not in settings.allowed_api_keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return api_key


def require_api_key() -> str:
    """
    Convenience function to get the API key dependency.
    Same as `api_key_auth`.
    """
    return api_key_auth


class APIKeyMiddleware:
    """
    ASGI middleware that enforces API key authentication on all routes.
    Use this if you want to enforce API keys globally.

    Example:
        app.add_middleware(APIKeyMiddleware)
    """

    def __init__(self, app):
        self.app = app
        self._allowed_keys: set[str] = set()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Import here to avoid circular dependency
        from starlette.responses import Response
        from core.config import settings

        headers = dict(scope.get("headers", []))
        api_key = None

        # Check X-API-Key header
        if b"x-api-key" in headers:
            api_key = headers[b"x-api-key"].decode("utf-8")
        # Check Authorization header
        elif b"authorization" in headers:
            auth_header = headers[b"authorization"].decode("utf-8")
            if auth_header.startswith("Bearer "):
                api_key = auth_header[7:]

        if not api_key:
            response = Response(
                content='{"detail":"API key required"}',
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                media_type="application/json",
            )
            await response(scope, receive, send)
            return

        if api_key not in settings.allowed_api_keys:
            response = Response(
                content='{"detail":"Invalid API key"}',
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                media_type="application/json",
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
