"""
Agent 4: Report Generation Agent
──────────────────────────────────
Responsibilities:
  - Synthesise all prior agent outputs into a structured audit report
  - Use LLM with RAG-retrieved regulatory context for factual grounding
  - Generate both structured fields AND a full natural language report

Input:  AFRISState (uses state["transaction"] + state["enriched"] + state["risk"])
Output: AFRISState with state["report"] populated (AuditReport)
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog

from agents.base_agent import BaseAgent
from api.schemas.models import (
    AuditReport,
    EnrichedEntityBundle,
    RiskAssessment,
    TransactionRecord,
)
from core.config import settings
from core.llm_client import get_llm_client, parse_json_response
from core.vector_store import get_vector_store
from langchain_core.messages import HumanMessage, SystemMessage

log = structlog.get_logger(__name__)

REPORT_SYSTEM_PROMPT = """You are a senior compliance officer and financial crime expert writing
a formal audit report for regulators and compliance teams.

Write a comprehensive, professional AML compliance report based on the transaction analysis provided.
The report must be factual, precise, and suitable for regulatory submission.

Return a JSON object with EXACTLY these keys:
{
  "executive_summary": "2-3 sentence high-level summary",
  "entity_analysis": "Detailed paragraph on each entity, their risk profile and enrichment findings",
  "risk_factors": ["List", "of", "specific", "risk", "factors", "identified"],
  "regulatory_references": ["FATF Recommendation 16", "FinCEN Rule 31 CFR 1010.311", "..."],
  "recommended_actions": ["Action 1", "Action 2", "..."],
  "full_report_text": "Complete multi-paragraph formal report text"
}

Guidelines:
- full_report_text should be 400–800 words, formal tone, structured with sections
- regulatory_references should cite real AML/CFT regulations relevant to the findings
- recommended_actions should be specific and actionable (e.g., "File SAR within 30 days")
- Do NOT fabricate data — only refer to what was provided
"""


class ReportGenerationAgent(BaseAgent):
    name = "ReportGenerationAgent"

    def __init__(self, use_rag: bool = True):
        self._llm = get_llm_client()
        self._vector_store = None
        if use_rag:
            try:
                self._vector_store = get_vector_store()
            except Exception as exc:
                log.warning("Vector store unavailable for report agent", error=str(exc))

    # ─── Main entrypoint ──────────────────────────────────────────────────────

    async def run(self, state: dict[str, Any]) -> dict[str, Any]:
        tx_data = state["transaction"]
        tx = TransactionRecord(**tx_data) if isinstance(tx_data, dict) else tx_data

        enriched_data = state.get("enriched")
        enriched = (
            EnrichedEntityBundle(**enriched_data)
            if isinstance(enriched_data, dict) and enriched_data
            else EnrichedEntityBundle(transaction_id=tx.id)
        )

        risk_data = state.get("risk")
        risk = (
            RiskAssessment(**risk_data)
            if isinstance(risk_data, dict) and risk_data
            else None
        )

        if risk is None:
            log.error("No risk assessment available for report generation")
            return {**state, "errors": state.get("errors", []) + ["ReportAgent: missing risk assessment"]}

        # RAG: retrieve regulatory docs relevant to the risk flags
        rag_context = self._retrieve_regulatory_context(risk, enriched)

        # Generate report via LLM
        report_fields = await self._generate_report_llm(tx, enriched, risk, rag_context)

        # Build AuditReport — fallback to template if LLM fails
        if not report_fields:
            report_fields = self._fallback_template(tx, enriched, risk)

        report = AuditReport(
            transaction_id=tx.id,
            generated_at=datetime.utcnow(),
            risk_score=risk.risk_score,
            risk_level=risk.risk_level,
            executive_summary=report_fields.get("executive_summary", ""),
            entity_analysis=report_fields.get("entity_analysis", ""),
            risk_factors=report_fields.get("risk_factors", risk.triggered_flags),
            regulatory_references=report_fields.get("regulatory_references", []),
            recommended_actions=report_fields.get("recommended_actions", []),
            full_report_text=report_fields.get("full_report_text", ""),
            metadata={
                "rag_context_count": len(rag_context),
                "llm_provider": settings.llm_provider,
                "pipeline_errors": state.get("errors", []),
            },
        )

        log.info(
            "Report generated",
            transaction_id=tx.id,
            risk_level=risk.risk_level,
            report_id=report.report_id,
        )

        return {**state, "report": report.model_dump()}

    # ─── RAG retrieval ────────────────────────────────────────────────────────

    def _retrieve_regulatory_context(
        self, risk: RiskAssessment, enriched: EnrichedEntityBundle
    ) -> list[str]:
        if not self._vector_store:
            return []

        queries = []
        if "SANCTIONS_HIT" in risk.triggered_flags:
            queries.append("OFAC sanctions AML compliance requirements SAR filing")
        if any("OFFSHORE" in f for f in risk.triggered_flags):
            queries.append("offshore jurisdiction shell company AML red flags FATF")
        if "very_high_amount" in risk.triggered_flags or "high_amount" in risk.triggered_flags:
            queries.append("large cash transaction reporting CTR FinCEN threshold")
        if not queries:
            queries.append("AML transaction monitoring suspicious activity")

        context_docs: list[str] = []
        try:
            for query in queries[:2]:
                results = self._vector_store.similarity_search(query, k=2)
                context_docs.extend(r["content"] for r in results)
        except Exception as exc:
            log.warning("RAG retrieval failed in report agent", error=str(exc))

        return context_docs[:4]  # Top 4 docs max

    # ─── LLM report generation ────────────────────────────────────────────────

    async def _generate_report_llm(
        self,
        tx: TransactionRecord,
        enriched: EnrichedEntityBundle,
        risk: RiskAssessment,
        rag_context: list[str],
    ) -> dict:
        entity_block = "\n".join(
            f"  • {e.name} ({e.type}): sanctions={e.sanctions_hit}, "
            f"jurisdiction={e.jurisdiction or 'unknown'}, "
            f"status={e.status or 'unknown'}, "
            f"flags={', '.join(e.risk_flags) or 'none'}"
            for e in enriched.entities[:15]
        )

        feature_block = "\n".join(
            f"  • {f.name}: {'+' + str(f.score_contribution) + ' pts' if f.triggered else 'not triggered'}"
            + (f" — {f.detail}" if f.detail else "")
            for f in risk.features
        )

        rag_block = (
            "\n\nRelevant Regulatory Context:\n" + "\n---\n".join(rag_context)
            if rag_context
            else ""
        )

        user_prompt = f"""TRANSACTION ANALYSIS SUMMARY
==============================
Transaction ID: {tx.id}
Date: {tx.timestamp.isoformat()}
Sender: {tx.sender_name}
Receiver: {tx.receiver_name}
Amount: {tx.amount:,.2f} {tx.currency}
Description: {tx.description}

RISK ASSESSMENT
==============================
Risk Score: {risk.risk_score}/100
Risk Level: {risk.risk_level}
Rule-Based Score: {risk.rule_based_score}
LLM Adjustment: +{risk.llm_adjustment}
LLM Reasoning: {risk.llm_reasoning or 'N/A'}

RISK FEATURES
{feature_block}

ENRICHED ENTITIES
{entity_block}
{rag_block}

Generate the compliance report JSON now."""

        messages = [
            SystemMessage(content=REPORT_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = await self._llm.ainvoke(messages)
            return parse_json_response(response.content)
        except Exception as exc:
            log.error("LLM report generation failed", error=str(exc))
            return {}

    # ─── Fallback template (no LLM) ───────────────────────────────────────────

    @staticmethod
    def _fallback_template(
        tx: TransactionRecord,
        enriched: EnrichedEntityBundle,
        risk: RiskAssessment,
    ) -> dict:
        flags_str = ", ".join(risk.triggered_flags) or "None"
        return {
            "executive_summary": (
                f"Transaction {tx.id} between {tx.sender_name} and {tx.receiver_name} "
                f"for {tx.amount:,.2f} {tx.currency} has been assigned a risk score of "
                f"{risk.risk_score}/100 ({risk.risk_level})."
            ),
            "entity_analysis": (
                f"The analysis identified {len(enriched.entities)} entities. "
                f"Risk flags triggered: {flags_str}."
            ),
            "risk_factors": risk.triggered_flags,
            "regulatory_references": [
                "FATF Recommendation 20 — Reporting of suspicious transactions",
                "FinCEN SAR Filing Requirements (31 CFR 1020.320)",
            ],
            "recommended_actions": (
                ["File Suspicious Activity Report (SAR) immediately", "Freeze account pending investigation"]
                if risk.risk_level in {"HIGH", "CRITICAL"}
                else ["Flag for enhanced due diligence review", "Monitor account for 90 days"]
            ),
            "full_report_text": (
                f"COMPLIANCE REPORT\n"
                f"Transaction ID: {tx.id}\n"
                f"Risk Score: {risk.risk_score}/100 — {risk.risk_level}\n"
                f"Triggered Flags: {flags_str}\n"
                f"This report was generated by the AFRIS automated system."
            ),
        }

