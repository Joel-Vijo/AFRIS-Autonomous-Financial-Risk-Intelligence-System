"""
SQLAlchemy ORM models for AFRIS persistent storage.
Compatible with SQLAlchemy 1.4.x
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional, Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy import Column
from sqlalchemy.orm import declarative_base, relationship

from core.database import Base


def new_uuid() -> str:
    return str(uuid.uuid4())


class TransactionModel(Base):
    __tablename__ = "transactions"

    id = Column(String(36), primary_key=True, default=new_uuid)
    sender_name = Column(String(255), nullable=False)
    receiver_name = Column(String(255), nullable=False)
    amount = Column(Float, nullable=False)
    currency = Column(String(3), nullable=False)
    description = Column(Text, default="")
    sender_account = Column(String(255), default="")
    receiver_account = Column(String(255), default="")
    timestamp = Column(DateTime(timezone=True), nullable=False)
    metadata_json = Column(JSON, default=dict)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now()
    )

    jobs: List["AnalysisJobModel"] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )


class AnalysisJobModel(Base):
    __tablename__ = "analysis_jobs"

    id = Column(String(36), primary_key=True, default=new_uuid)
    transaction_id = Column(
        String(36), ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False
    )
    status = Column(String(20), default="queued")
    current_stage = Column(String(50), nullable=True)
    priority = Column(String(10), default="normal")
    progress_pct = Column(Integer, default=0)
    error_message = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now()
    )
    completed_at = Column(
        DateTime(timezone=True), nullable=True
    )

    transaction: TransactionModel = relationship(back_populates="jobs")
    report: Optional["AuditReportModel"] = relationship(
        back_populates="job", uselist=False
    )
    progress: List["JobProgressModel"] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class AuditReportModel(Base):
    __tablename__ = "audit_reports"

    id = Column(String(36), primary_key=True, default=new_uuid)
    job_id = Column(
        String(36), ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False
    )
    transaction_id = Column(String(36), nullable=False, index=True)
    risk_score = Column(Integer, nullable=False)
    risk_level = Column(String(10), nullable=False)
    executive_summary = Column(Text, default="")
    entity_analysis = Column(Text, default="")
    risk_factors_json = Column(JSON, default=list)
    regulatory_references_json = Column(JSON, default=list)
    recommended_actions_json = Column(JSON, default=list)
    full_report_text = Column(Text, default="")
    entities_json = Column(JSON, default=dict)
    risk_assessment_json = Column(JSON, default=dict)
    generated_at = Column(
        DateTime(timezone=True), server_default=func.now()
    )

    job: AnalysisJobModel = relationship(back_populates="report")


class EntityRecordModel(Base):
    """Stores extracted/enriched entities for analytics and audit trail."""
    __tablename__ = "entity_records"

    id = Column(String(36), primary_key=True, default=new_uuid)
    transaction_id = Column(String(36), nullable=False, index=True)
    name = Column(String(255), nullable=False, index=True)
    entity_type = Column(String(20), nullable=False)
    jurisdiction = Column(String(100), nullable=True)
    sanctions_hit = Column(Boolean, default=False)
    pep_hit = Column(Boolean, default=False)
    risk_flags_json = Column(JSON, default=list)
    enriched_data_json = Column(JSON, default=dict)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now()
    )


class JobProgressModel(Base):
    """Stores real-time progress updates for transaction analysis jobs."""
    __tablename__ = "job_progress"

    id = Column(String(36), primary_key=True, default=new_uuid)
    job_id = Column(
        String(36), ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    stage = Column(String(50), nullable=False)
    progress_pct = Column(Integer, nullable=False)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now()
    )

    job: AnalysisJobModel = relationship(back_populates="progress")
