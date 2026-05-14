"""
Transactions router — submit and poll transaction analysis jobs.

Endpoints:
  POST /api/v1/transactions/analyze          — submit single transaction
  POST /api/v1/transactions/batch            — submit batch
  GET  /api/v1/transactions/{id}/status      — poll job status
  GET  /api/v1/transactions/                 — list recent transactions
  WS   /api/v1/transactions/{id}/progress    — WebSocket progress stream
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.websockets import WebSocket, WebSocketDisconnect
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas.models import (
    BatchTransactionRequest,
    JobStatus,
    TransactionRecord,
    TransactionSubmitRequest,
    TransactionSubmitResponse,
)
from core.database import get_db
from models.orm_models import AnalysisJobModel, AuditReportModel, TransactionModel
from orchestrator.graph import run_pipeline

log = structlog.get_logger(__name__)
router = APIRouter()

# ─── WebSocket manager for progress broadcasting ──────────────────────────────
class WebSocketConnectionManager:
    """Manages WebSocket connections for real-time progress reporting."""

    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}

    async def connect(self, job_id: str, websocket: WebSocket) -> None:
        """Accept WebSocket connection and register it."""
        await websocket.accept()
        self.active_connections[job_id] = websocket
        log.info("WebSocket connected", job_id=job_id)

    async def disconnect(self, job_id: str) -> None:
        """Remove WebSocket connection."""
        if job_id in self.active_connections:
            del self.active_connections[job_id]
            log.info("WebSocket disconnected", job_id=job_id)

    async def send_progress(self, job_id: str, stage: str, progress_pct: int) -> None:
        """Send progress update to connected WebSocket."""
        if job_id not in self.active_connections:
            return
        try:
            await self.active_connections[job_id].send_json({
                "type": "progress",
                "job_id": job_id,
                "stage": stage,
                "progress_pct": progress_pct,
                "timestamp": datetime.utcnow().isoformat(),
            })
        except Exception as exc:
            log.warning("Failed to send WebSocket message", job_id=job_id, error=str(exc))
            await self.disconnect(job_id)


ws_manager = WebSocketConnectionManager()


# ─── Background task ─────────────────────────────────────────────────────────

async def _run_analysis_task(
    transaction_data: dict[str, Any],
    job_id: str,
    db_session_factory,
) -> None:
    """
    Background task: runs the full AFRIS pipeline and persists results.
    Updates progress at each pipeline stage via both DB and WebSocket.
    """
    from core.database import get_db_session
    from models.orm_models import AuditReportModel, JobProgressModel

    async def update_progress(stage: str, pct: int) -> None:
        """Update job progress in DB and broadcast to WebSocket."""
        async with get_db_session() as session:
            job = await session.get(AnalysisJobModel, job_id)
            if job:
                job.current_stage = stage
                job.progress_pct = pct
                # Save progress history record
                progress = JobProgressModel(
                    job_id=job_id,
                    stage=stage,
                    progress_pct=pct,
                )
                session.add(progress)
                await session.commit()

        # Broadcast to WebSocket
        await ws_manager.send_progress(job_id, stage, pct)

    async with get_db_session() as session:
        # Update job status → processing
        job = await session.get(AnalysisJobModel, job_id)
        if not job:
            log.error("Job not found in background task", job_id=job_id)
            return
        job.status = "processing"
        job.current_stage = "extract_entities"
        await session.commit()

    try:
        # Run full pipeline with progress callback
        final_state = await run_pipeline(
            transaction_data,
            progress_callback=update_progress,
        )

        # Wire MLflow tracking (non-blocking, graceful if not enabled)
        from mlops.tracking import tracker
        tracker.log_pipeline_result(final_state)

        report_data = final_state.get("report")
        risk_data = final_state.get("risk")
        enriched_data = final_state.get("enriched", {})
        errors = final_state.get("errors", [])

        # Helper to recursively convert datetime to string for JSON serialization
        def sanitize_for_json(obj):
            if isinstance(obj, dict):
                return {k: sanitize_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [sanitize_for_json(i) for i in obj]
            elif isinstance(obj, datetime):
                return obj.isoformat()
            return obj

        enriched_data = sanitize_for_json(enriched_data)
        risk_data = sanitize_for_json(risk_data)

        async with get_db_session() as session:
            job = await session.get(AnalysisJobModel, job_id)
            job.status = "completed" if not errors else "completed_with_warnings"
            job.current_stage = "done"
            job.progress_pct = 100
            job.completed_at = datetime.utcnow()
            
            # Save errors/warnings to database
            if errors:
                job.error_message = " | ".join(errors)

            if report_data:
                report = AuditReportModel(
                    id=report_data.get("report_id", str(uuid.uuid4())),
                    job_id=job_id,
                    transaction_id=transaction_data["id"],
                    risk_score=report_data.get("risk_score", 0),
                    risk_level=report_data.get("risk_level", "UNKNOWN"),
                    executive_summary=report_data.get("executive_summary", ""),
                    entity_analysis=report_data.get("entity_analysis", ""),
                    risk_factors_json=report_data.get("risk_factors", []),
                    regulatory_references_json=report_data.get("regulatory_references", []),
                    recommended_actions_json=report_data.get("recommended_actions", []),
                    full_report_text=report_data.get("full_report_text", ""),
                    entities_json=enriched_data or {},
                    risk_assessment_json=risk_data or {},
                )
                session.add(report)
                job.report = report

            await session.commit()
            log.info("Job completed", job_id=job_id, status=job.status)

    except Exception as exc:
        log.error("Pipeline failed", job_id=job_id, error=str(exc), exc_info=True)
        from core.database import get_db_session
        async with get_db_session() as session:
            job = await session.get(AnalysisJobModel, job_id)
            if job:
                job.status = "failed"
                job.error_message = str(exc)
                job.completed_at = datetime.utcnow()
                await session.commit()


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.post(
    "/analyze",
    response_model=TransactionSubmitResponse,
    status_code=202,
    summary="Submit a transaction for risk analysis",
)
async def analyze_transaction(
    request: TransactionSubmitRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Accepts a financial transaction and queues it for asynchronous analysis.
    Returns a job_id to poll for status.
    """
    tx = request.transaction
    job_id = str(uuid.uuid4())

    # Persist transaction
    tx_model = TransactionModel(
        id=tx.id,
        sender_name=tx.sender_name,
        receiver_name=tx.receiver_name,
        amount=tx.amount,
        currency=tx.currency,
        description=tx.description,
        sender_account=tx.sender_account,
        receiver_account=tx.receiver_account,
        timestamp=tx.timestamp,
        metadata_json=tx.metadata,
    )
    db.add(tx_model)

    # Persist job record
    job = AnalysisJobModel(
        id=job_id,
        transaction_id=tx.id,
        status="queued",
        priority=request.priority,
    )
    db.add(job)
    await db.commit()

    # Enqueue background analysis
    background_tasks.add_task(
        _run_analysis_task,
        tx.model_dump(mode="json"),
        job_id,
        None,
    )

    log.info("Transaction queued", transaction_id=tx.id, job_id=job_id)
    return TransactionSubmitResponse(
        job_id=job_id,
        transaction_id=tx.id,
        status="queued",
        message="Transaction accepted. Poll /status for results.",
    )


@router.post(
    "/batch",
    summary="Submit a batch of transactions",
)
async def analyze_batch(
    request: BatchTransactionRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Submit up to 500 transactions for parallel analysis."""
    results = []
    for tx in request.transactions:
        submit = TransactionSubmitRequest(transaction=tx, priority=request.priority)
        resp = await analyze_transaction(submit, background_tasks, db)
        results.append({"transaction_id": tx.id, "job_id": resp.job_id})
    return {"submitted": len(results), "jobs": results}


from fastapi import UploadFile, File
import pandas as pd
import math

@router.post(
    "/upload",
    summary="Upload a CSV or Excel file of transactions",
)
async def upload_transactions(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: AsyncSession = Depends(get_db),
):
    """Parse a CSV or Excel file and submit all valid transactions as a batch."""
    try:
        content = await file.read()
        import io
        if file.filename and file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        else:
            df = pd.read_excel(io.BytesIO(content))
            
        transactions = []
        for _, row in df.iterrows():
            # handle NaNs gracefully
            def clean_str(val):
                return str(val).strip() if pd.notna(val) else ""
            
            tx = TransactionRecord(
                sender_name=clean_str(row.get("sender_name", "")),
                receiver_name=clean_str(row.get("receiver_name", "")),
                amount=float(row.get("amount", 0.0)) if pd.notna(row.get("amount")) else 0.0,
                currency=clean_str(row.get("currency", "USD"))[:3].upper() or "USD",
                description=clean_str(row.get("description", "")),
                sender_account=clean_str(row.get("sender_account", "")),
                receiver_account=clean_str(row.get("receiver_account", "")),
            )
            # Basic validation check
            if tx.sender_name and tx.receiver_name and tx.amount > 0:
                transactions.append(tx)
                
        if not transactions:
            raise HTTPException(status_code=400, detail="No valid transactions found in the file. Ensure columns match the expected schema.")
            
        # Submit as batch
        batch_req = BatchTransactionRequest(transactions=transactions[:500], priority="normal")
        return await analyze_batch(batch_req, background_tasks, db)
        
    except Exception as exc:
        log.error("File upload parsing failed", error=str(exc))
        raise HTTPException(status_code=400, detail=f"Failed to process file: {str(exc)}")


@router.get(
    "/{transaction_id}/status",
    response_model=JobStatus,
    summary="Get analysis job status",
)
async def get_job_status(
    transaction_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Poll the status of an analysis job by transaction ID."""
    from sqlalchemy.orm import selectinload
    result = await db.execute(
        select(AnalysisJobModel)
        .options(selectinload(AnalysisJobModel.report))
        .where(AnalysisJobModel.transaction_id == transaction_id)
        .order_by(AnalysisJobModel.created_at.desc())
        .limit(1)
    )
    job = result.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail=f"No job found for transaction {transaction_id}")

    report_id = job.report.id if job.report else None

    return JobStatus(
        job_id=job.id,
        transaction_id=job.transaction_id,
        status=job.status,  # type: ignore
        current_stage=job.current_stage,
        progress_pct=job.progress_pct,
        created_at=job.created_at,
        completed_at=job.completed_at,
        error_message=job.error_message,
        report_id=report_id,
    )


# ─── WebSocket endpoint for real-time progress ────────────────────────────────

@router.websocket("/{transaction_id}/progress")
async def websocket_endpoint(
    websocket: WebSocket,
    transaction_id: str,
):
    """
    WebSocket endpoint for real-time progress reporting.

    Clients can connect and receive progress updates as the pipeline executes.
    Progress is sent after each pipeline stage completes.

    Message format:
    - Sent by server: {"type": "progress", "job_id": "...", "stage": "...", "progress_pct": 25}
    - Connection close: {"type": "done"} or {"type": "error", "message": "..."}
    """
    await ws_manager.connect(transaction_id, websocket)
    try:
        # Initial connection message
        await websocket.send_json({
            "type": "connected",
            "job_id": transaction_id,
            "message": "Connected to progress stream",
        })

        while True:
            # Wait for client messages (keep-alive, cancel request)
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)

                if data == "ping":
                    await websocket.send_text("pong")
                elif data == "cancel":
                    # Client requests to cancel the job
                    await websocket.send_json({
                        "type": "cancelling",
                        "job_id": transaction_id,
                    })
                    # In a real implementation, this would set job.status = "cancelled"
            except asyncio.TimeoutError:
                # Send keep-alive
                await websocket.send_json({"type": "ping"})

    except WebSocketDisconnect:
        log.info("WebSocket disconnected", job_id=transaction_id)
    except Exception as exc:
        log.error("WebSocket error", job_id=transaction_id, error=str(exc))
        await websocket.send_json({
            "type": "error",
            "message": str(exc),
        })
    finally:
        await ws_manager.disconnect(transaction_id)


@router.get(
    "",
    summary="List recent transactions",
)
async def list_transactions(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """Return a paginated list of recently submitted transactions."""
    result = await db.execute(
        select(TransactionModel)
        .order_by(TransactionModel.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    txs = result.scalars().all()
    return {
        "total": len(txs),
        "offset": offset,
        "limit": limit,
        "transactions": [
            {
                "id": t.id,
                "sender_name": t.sender_name,
                "receiver_name": t.receiver_name,
                "amount": t.amount,
                "currency": t.currency,
                "created_at": t.created_at.isoformat(),
            }
            for t in txs
        ],
    }
