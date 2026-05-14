"""
API Pydantic schemas — input/output contracts for all agents and endpoints.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Any, Optional
from pydantic import BaseModel, Field, field_validator
import uuid


# ─────────────────────────── Transaction ───────────────────────────

class TransactionRecord(BaseModel):
    """Raw input transaction submitted by the client."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender_name: str
    receiver_name: str
    amount: float = Field(gt=0)
    currency: str = Field(min_length=3, max_length=3)
    description: str = Field(default="")
    sender_account: str = Field(default="")
    receiver_account: str = Field(default="")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("currency")
    @classmethod
    def uppercase_currency(cls, v: str) -> str:
        return v.upper()


class TransactionSubmitRequest(BaseModel):
    transaction: TransactionRecord
    priority: Literal["low", "normal", "high"] = "normal"
    callback_url: Optional[str] = None


class TransactionSubmitResponse(BaseModel):
    job_id: str
    transaction_id: str
    status: str = "queued"
    message: str


class BatchTransactionRequest(BaseModel):
    transactions: list[TransactionRecord] = Field(min_length=1, max_length=500)
    priority: Literal["low", "normal", "high"] = "normal"


# ─────────────────────────── Entity ────────────────────────────────

class RawEntity(BaseModel):
    text: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    start: int = 0
    end: int = 0


class EntityBundle(BaseModel):
    """Output of Entity Extraction Agent."""
    transaction_id: str
    persons: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    ibans: list[str] = Field(default_factory=list)
    currencies: list[str] = Field(default_factory=list)
    raw_entities: list[RawEntity] = Field(default_factory=list)
    extraction_method: str = "hybrid"
    extracted_at: datetime = Field(default_factory=datetime.utcnow)


class EnrichedEntity(BaseModel):
    """A single entity enriched with external data."""
    name: str
    type: Literal["person", "company", "country", "unknown"]
    jurisdiction: Optional[str] = None
    registration_number: Optional[str] = None
    incorporation_date: Optional[str] = None
    company_type: Optional[str] = None
    status: Optional[str] = None        # "active", "dissolved", "unknown"
    sanctions_hit: bool = False
    sanctions_details: Optional[str] = None
    sanctions_list: Optional[str] = None  # e.g., "OFAC SDN", "UN Consolidated"
    pep_hit: bool = False
    news_summary: Optional[str] = None
    opencorporates_url: Optional[str] = None
    risk_flags: list[str] = Field(default_factory=list)
    data_sources: list[str] = Field(default_factory=list)


class EnrichedEntityBundle(BaseModel):
    """Output of Data Enrichment Agent."""
    transaction_id: str
    entities: list[EnrichedEntity] = Field(default_factory=list)
    enrichment_sources: list[str] = Field(default_factory=list)
    enriched_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────── Risk ──────────────────────────────────

class RiskFeature(BaseModel):
    name: str
    score_contribution: int
    triggered: bool
    detail: str = ""


class RiskAssessment(BaseModel):
    """Output of Risk Scoring Agent."""
    transaction_id: str
    risk_score: int = Field(ge=0, le=100)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    rule_based_score: int
    llm_adjustment: int
    ml_adjustment: int = 0
    ml_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    features: list[RiskFeature] = Field(default_factory=list)
    triggered_flags: list[str] = Field(default_factory=list)
    llm_reasoning: str = ""
    rag_context_used: list[str] = Field(default_factory=list)
    scored_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────── Report ────────────────────────────────

class AuditReport(BaseModel):
    """Output of Report Generation Agent — the final deliverable."""
    transaction_id: str
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    risk_score: int
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    executive_summary: str
    entity_analysis: str
    risk_factors: list[str] = Field(default_factory=list)
    regulatory_references: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    full_report_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────── Pipeline State ────────────────────────

class AFRISState(BaseModel):
    """LangGraph state object passed between agents."""
    transaction: TransactionRecord
    entities: Optional[EntityBundle] = None
    enriched: Optional[EnrichedEntityBundle] = None
    risk: Optional[RiskAssessment] = None
    report: Optional[AuditReport] = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ─────────────────────────── Job Status ────────────────────────────

class JobStatus(BaseModel):
    job_id: str
    transaction_id: str
    status: Literal["queued", "processing", "completed", "completed_with_warnings", "failed"]
    current_stage: Optional[str] = None
    progress_pct: int = 0
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    report_id: Optional[str] = None


class JobProgress(BaseModel):
    """Progress update from WebSocket or history."""
    job_id: str
    stage: str
    progress_pct: int
    timestamp: datetime
