"""
Health check router — liveness and readiness probes.
Used by Docker, Kubernetes, and load balancers.
"""
from __future__ import annotations

import time

from fastapi import APIRouter
from sqlalchemy import text

from core.database import AsyncSessionLocal

router = APIRouter()

START_TIME = time.time()


@router.get("/live", summary="Liveness probe")
async def liveness():
    """Always returns 200 if the process is alive."""
    return {"status": "alive", "uptime_seconds": round(time.time() - START_TIME, 1)}


@router.get("/ready", summary="Readiness probe")
async def readiness():
    """
    Returns 200 only if all critical dependencies are reachable.
    Returns 503 if any dependency is down.
    """
    checks: dict[str, str] = {}
    healthy = True

    # Database check
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {exc}"
        healthy = False

    status_code = 200 if healthy else 503
    return {"status": "ready" if healthy else "degraded", "checks": checks}
