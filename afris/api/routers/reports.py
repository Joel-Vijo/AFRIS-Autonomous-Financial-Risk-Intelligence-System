"""
Reports router — retrieve and download audit reports.

Endpoints:
  GET  /api/v1/reports/                         — list recent reports
  GET  /api/v1/reports/transaction/{tx_id}      — get report by transaction
  GET  /api/v1/reports/{report_id}/download     — download as plain text
  GET  /api/v1/reports/{report_id}              — get full report

NOTE: Static path segments (/transaction/, /download) must be declared
before wildcard routes (/{report_id}) to avoid FastAPI swallowing them.
"""
from __future__ import annotations

import structlog
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import get_db
from models.orm_models import AuditReportModel

log = structlog.get_logger(__name__)
router = APIRouter()


def _report_to_dict(r: AuditReportModel) -> dict:
    return {
        "report_id": r.id,
        "transaction_id": r.transaction_id,
        "risk_score": r.risk_score,
        "risk_level": r.risk_level,
        "executive_summary": r.executive_summary,
        "entity_analysis": r.entity_analysis,
        "risk_factors": r.risk_factors_json,
        "regulatory_references": r.regulatory_references_json,
        "recommended_actions": r.recommended_actions_json,
        "full_report_text": r.full_report_text,
        "risk_assessment": r.risk_assessment_json,
        "entities": r.entities_json,
        "generated_at": r.generated_at.isoformat(),
    }


# ── Static paths first (must be before wildcard /{report_id}) ─────────────────

@router.get("", summary="List recent audit reports")
async def list_reports(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    risk_level: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    query = select(AuditReportModel).order_by(AuditReportModel.generated_at.desc())
    if risk_level:
        query = query.where(AuditReportModel.risk_level == risk_level.upper())
    query = query.offset(offset).limit(limit)
    result = await db.execute(query)
    reports = result.scalars().all()
    return {
        "total": len(reports),
        "reports": [
            {
                "report_id": r.id,
                "transaction_id": r.transaction_id,
                "risk_score": r.risk_score,
                "risk_level": r.risk_level,
                "generated_at": r.generated_at.isoformat(),
            }
            for r in reports
        ],
    }


@router.get(
    "/transaction/{transaction_id}",
    summary="Get audit report by transaction ID",
)
async def get_report_by_transaction(
    transaction_id: str,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(AuditReportModel)
        .where(AuditReportModel.transaction_id == transaction_id)
        .order_by(AuditReportModel.generated_at.desc())
        .limit(1)
    )
    report = result.scalar_one_or_none()
    if not report:
        raise HTTPException(
            status_code=404,
            detail=f"No report found for transaction {transaction_id}",
        )
    return _report_to_dict(report)


# ── Wildcard paths last ────────────────────────────────────────────────────────

@router.get(
    "/{report_id}/download",
    response_class=PlainTextResponse,
    summary="Download report as plain text",
)
async def download_report(report_id: str, db: AsyncSession = Depends(get_db)):
    report = await db.get(AuditReportModel, report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
    return PlainTextResponse(
        content=report.full_report_text,
        headers={
            "Content-Disposition": f'attachment; filename="afris_report_{report_id[:8]}.txt"'
        },
    )


@router.get("/{report_id}", summary="Get audit report by ID")
async def get_report(report_id: str, db: AsyncSession = Depends(get_db)):
    report = await db.get(AuditReportModel, report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
    return _report_to_dict(report)
