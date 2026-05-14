"""
FastAPI Application — AFRIS REST API
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import sys
sys.stdout.reconfigure(encoding='utf-8')

from api.middleware.logging import LoggingMiddleware
from api.routers import health, reports, transactions
from core.config import settings
from core.database import init_db

log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    log.info("AFRIS starting up", version=settings.app_version, env=settings.debug)
    await init_db()
    log.info("Database initialized")
    yield
    log.info("AFRIS shutting down")


app = FastAPI(
    title="AFRIS — Autonomous Financial Risk Intelligence System",
    description=(
        "Production-grade multi-agent system for financial transaction risk analysis. "
        "Extracts entities, enriches with external data, scores risk, and generates audit reports."
    ),
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── Middleware ───────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add structured logging middleware
app.add_middleware(LoggingMiddleware)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log every request with timing."""
    start = time.perf_counter()
    request_id = request.headers.get("X-Request-ID", "N/A")
    log.info(
        "Request received",
        method=request.method,
        path=request.url.path,
        request_id=request_id,
    )
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    log.info(
        "Request completed",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        elapsed_ms=elapsed_ms,
        request_id=request_id,
    )
    return response


# ─── Global error handler ─────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception", path=request.url.path, error=str(exc), exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please contact support.", "type": type(exc).__name__},
    )


# ─── Routers ──────────────────────────────────────────────────────────────────

app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(transactions.router, prefix="/api/v1/transactions", tags=["Transactions"])
app.include_router(reports.router, prefix="/api/v1/reports", tags=["Reports"])


from fastapi.staticfiles import StaticFiles

@app.get("/api", include_in_schema=False)
async def root():
    return {
        "system": "AFRIS",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health/live",
    }

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
