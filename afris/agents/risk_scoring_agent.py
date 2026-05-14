"""
Agent 3: Risk Scoring Agent
────────────────────────────
Responsibilities:
  - Compute a 0–100 risk score using hybrid approach:
      1. Rule-based scoring (deterministic, fast, capped at 85)
      2. LLM reasoning for "suspiciousness" of description (0–15 pts)
      3. RAG context injection from vector store (sanctions/regulatory docs)
  - Assign risk level (LOW / MEDIUM / HIGH / CRITICAL)
  - Return structured RiskAssessment with per-feature breakdown

Input:  AFRISState (uses state["enriched"] + state["transaction"])
Output: AFRISState with state["risk"] populated (RiskAssessment)

Scoring Formula:
  score = min(rule_score, 85) + llm_adjustment (0–15)
  capped at 100

Rule Feature Weights:
  sanctions_hit            → +40
  pep_hit                  → +20
  offshore_jurisdiction    → +20 (per entity, capped at 20)
  high_risk_country        → +15 (per entity, capped at 15)
  very_high_amount         → +15 (> $1M)
  high_amount              → +10 (> $100k)
  missing_registration     → +10
  dissolved_company        → +10
  no_opencorporates_record → +5
"""
from __future__ import annotations

from typing import Any

import structlog

from agents.base_agent import BaseAgent
from api.schemas.models import (
    EnrichedEntityBundle,
    RiskAssessment,
    RiskFeature,
    TransactionRecord,
)
from core.config import settings
from core.llm_client import get_llm_client, parse_json_response
from core.vector_store import get_vector_store
from langchain_core.messages import HumanMessage, SystemMessage
from models.risk_model import risk_model

log = structlog.get_logger(__name__)

RISK_SCORING_SYSTEM_PROMPT = """You are a senior AML (Anti-Money Laundering) compliance expert.

Analyse the financial transaction provided and rate the SUSPICIOUSNESS of the transaction description
on a scale of 0.0 (completely normal) to 1.0 (highly suspicious / likely fraudulent).

Consider these signals:
- Vague or evasive language in the description
- Mismatched sender/receiver names vs. description
- Circular or unusual fund flows
- References to services or goods inconsistent with amount
- Structured transactions designed to avoid reporting thresholds
- Use of multiple currency conversions
- Any patterns matching known AML typologies

Return ONLY valid JSON with this structure:
{
  "suspicion_score": 0.0,
  "reasoning": "Brief 2–3 sentence explanation",
  "aml_typology": "Name of matched typology or null"
}"""


class RiskScoringAgent(BaseAgent):
    name = "RiskScoringAgent"

    # Feature weight table
    FEATURE_WEIGHTS = {
        "sanctions_hit": 40,
        "pep_hit": 20,
        "offshore_jurisdiction": 20,
        "high_risk_country": 15,
        "very_high_amount": 15,
        "high_amount": 10,
        "dissolved_company": 10,
        "missing_registration": 10,
        "no_opencorporates_record": 5,
    }

    def __init__(self, use_llm: bool = True, use_rag: bool = True, use_ml: bool = True):
        self._use_llm = use_llm
        self._use_rag = use_rag
        self._use_ml = use_ml
        self._llm = None
        try:
            if use_llm:
                self._llm = get_llm_client()
        except Exception as exc:
            log.warning("LLM initialization failed, proceeding without LLM", error=str(exc))
        self._vector_store = None
        self._ml_model = None
        if use_rag:
            try:
                self._vector_store = get_vector_store()
            except Exception as exc:
                log.warning("Vector store unavailable, RAG disabled", error=str(exc))
        if use_ml:
            try:
                self._ml_model = risk_model
                if not self._ml_model._is_loaded:
                    self._ml_model.load()
            except Exception as exc:
                log.warning("ML model unavailable, ML scoring disabled", error=str(exc))

    # ─── Main entrypoint ──────────────────────────────────────────────────────

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        tx_data = state["transaction"]
        tx = TransactionRecord(**tx_data) if isinstance(tx_data, dict) else tx_data

        enriched_data = state.get("enriched")
        enriched = (
            EnrichedEntityBundle(**enriched_data)
            if isinstance(enriched_data, dict)
            else enriched_data
        )

        if enriched is None:
            log.warning("No enriched data, scoring from transaction only")
            enriched = EnrichedEntityBundle(transaction_id=tx.id)

        # 1. Rule-based scoring
        rule_score, features = self._rule_based_score(tx, enriched)

        # 2. RAG context retrieval
        rag_context: list[str] = []
        if self._vector_store:
            rag_context = self._retrieve_context(tx, enriched)

        # 3. LLM suspicion scoring
        llm_adjustment = 0
        llm_reasoning = ""
        if self._use_llm and self._llm:
            llm_adjustment, llm_reasoning = self._llm_score(tx, enriched, rag_context)

        # 4. ML model scoring (hybrid approach)
        ml_adjustment = 0
        ml_confidence = 0.0
        if self._use_ml and self._ml_model:
            ml_result = self._ml_score(tx, enriched)
            ml_adjustment = ml_result.get("adjustment", 0)
            ml_confidence = ml_result.get("confidence", 0.0)

        # 5. Combine and cap
        total_score = min(rule_score + llm_adjustment + ml_adjustment, 100)
        risk_level = self._assign_level(total_score)

        triggered_flags = [f.name for f in features if f.triggered]

        assessment = RiskAssessment(
            transaction_id=tx.id,
            risk_score=total_score,
            risk_level=risk_level,
            rule_based_score=rule_score,
            llm_adjustment=llm_adjustment,
            ml_adjustment=ml_adjustment,
            ml_confidence=ml_confidence,
            features=features,
            triggered_flags=triggered_flags,
            llm_reasoning=llm_reasoning,
            rag_context_used=rag_context,
        )

        log.info(
            "Risk assessment complete",
            transaction_id=tx.id,
            score=total_score,
            level=risk_level,
            flags=triggered_flags,
        )

        return {**state, "risk": assessment.model_dump()}

    # ─── Rule-based scoring ───────────────────────────────────────────────────

    def _rule_based_score(
        self, tx: TransactionRecord, enriched: EnrichedEntityBundle
    ) -> tuple[int, list[RiskFeature]]:
        score = 0
        features: list[RiskFeature] = []

        def add_feature(name: str, triggered: bool, contribution: int, detail: str = "") -> None:
            features.append(
                RiskFeature(
                    name=name,
                    score_contribution=contribution if triggered else 0,
                    triggered=triggered,
                    detail=detail,
                )
            )
            nonlocal score
            if triggered:
                score += contribution

        # ── Entity-level checks ───────────────────────────────────
        sanctions_hit = any(e.sanctions_hit for e in enriched.entities)
        add_feature(
            "sanctions_hit", sanctions_hit, self.FEATURE_WEIGHTS["sanctions_hit"],
            detail=next((e.name for e in enriched.entities if e.sanctions_hit), ""),
        )

        pep_hit = any(e.pep_hit for e in enriched.entities)
        add_feature("pep_hit", pep_hit, self.FEATURE_WEIGHTS["pep_hit"])

        offshore_entities = [
            e for e in enriched.entities
            if e.jurisdiction and any(
                kw in e.jurisdiction for kw in
                ["Cayman", "BVI", "Panama", "Seychelles", "Vanuatu", "Isle of Man"]
            )
        ]
        add_feature(
            "offshore_jurisdiction",
            bool(offshore_entities),
            self.FEATURE_WEIGHTS["offshore_jurisdiction"],
            detail=", ".join(e.jurisdiction or "" for e in offshore_entities),
        )

        high_risk = [
            e for e in enriched.entities
            if e.risk_flags and any("HIGH_RISK_COUNTRY" in f for f in e.risk_flags)
        ]
        add_feature(
            "high_risk_country",
            bool(high_risk),
            self.FEATURE_WEIGHTS["high_risk_country"],
        )

        dissolved = any(
            e.status == "dissolved" for e in enriched.entities if e.status
        )
        add_feature("dissolved_company", dissolved, self.FEATURE_WEIGHTS["dissolved_company"])

        missing_reg = any(
            "MISSING_REGISTRATION" in (e.risk_flags or []) for e in enriched.entities
        )
        add_feature("missing_registration", missing_reg, self.FEATURE_WEIGHTS["missing_registration"])

        no_oc = any(
            "NO_OPENCORPORATES_RECORD" in (e.risk_flags or []) for e in enriched.entities
        )
        add_feature("no_opencorporates_record", no_oc, self.FEATURE_WEIGHTS["no_opencorporates_record"])

        # ── Amount checks ─────────────────────────────────────────
        very_high = tx.amount >= settings.very_high_amount_threshold
        add_feature(
            "very_high_amount", very_high, self.FEATURE_WEIGHTS["very_high_amount"],
            detail=f"{tx.amount:,.2f} {tx.currency}",
        )

        high = (not very_high) and tx.amount >= settings.high_amount_threshold
        add_feature(
            "high_amount", high, self.FEATURE_WEIGHTS["high_amount"],
            detail=f"{tx.amount:,.2f} {tx.currency}",
        )

        return min(score, 85), features

    # ─── RAG context retrieval ────────────────────────────────────────────────

    def _retrieve_context(
        self, tx: TransactionRecord, enriched: EnrichedEntityBundle
    ) -> list[str]:
        query_parts = [tx.description]
        for entity in enriched.entities[:3]:
            query_parts.append(entity.name)
            if entity.jurisdiction:
                query_parts.append(entity.jurisdiction)
        query = " ".join(query_parts)

        try:
            results = self._vector_store.similarity_search(query, k=3)
            return [r["content"] for r in results]
        except Exception as exc:
            log.warning("RAG retrieval failed", error=str(exc))
            return []

    # ─── LLM scoring ──────────────────────────────────────────────────────────

    def _llm_score(
        self,
        tx: TransactionRecord,
        enriched: EnrichedEntityBundle,
        rag_context: list[str],
    ) -> tuple[int, str]:
        context_block = (
            "\n\nRelevant Regulatory Context:\n" + "\n---\n".join(rag_context)
            if rag_context
            else ""
        )

        entity_summary = "\n".join(
            f"- {e.name} ({e.type}): sanctions={e.sanctions_hit}, "
            f"jurisdiction={e.jurisdiction or 'unknown'}, flags={e.risk_flags}"
            for e in enriched.entities[:10]
        )

        user_prompt = f"""Transaction:
  Sender: {tx.sender_name}
  Receiver: {tx.receiver_name}
  Amount: {tx.amount:,.2f} {tx.currency}
  Description: {tx.description}

Enriched Entities:
{entity_summary}
{context_block}

Rate the suspiciousness of this transaction. Return only valid JSON."""

        messages = [
            SystemMessage(content=RISK_SCORING_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            # Add timeout to LLM call
            import asyncio
            from concurrent.futures import ThreadPoolExecutor, TimeoutError
            
            def llm_call():
                return self._llm.invoke(messages)
            
            with ThreadPoolExecutor() as executor:
                future = executor.submit(llm_call)
                response = future.result(timeout=30)  # 30 second timeout
                
            parsed = parse_json_response(response.content)
            suspicion_score = float(parsed.get("suspicion_score", 0.0))
            suspicion_score = max(0.0, min(1.0, suspicion_score))
            llm_adjustment = round(suspicion_score * 15)
            reasoning = parsed.get("reasoning", "")
            typology = parsed.get("aml_typology")
            if typology:
                reasoning = f"[{typology}] {reasoning}"
            return llm_adjustment, reasoning
            
        except TimeoutError:
            log.warning("LLM risk scoring timed out, using rule-based + ML only")
            return 0, "LLM timeout - using rule-based scoring only"
        except Exception as exc:
            log.warning("LLM risk scoring failed", error=str(exc))
            return 0, ""

    # ─── ML model scoring ─────────────────────────────────────────────────────

    def _ml_score(
        self, tx: TransactionRecord, enriched: EnrichedEntityBundle
    ) -> dict[str, float]:
        """
        Get risk adjustment from ML model.
        Returns adjustment (0-15 pts) and confidence score.
        """
        try:
            # Build transaction dict for model
            tx_dict = {
                "id": tx.id,
                "amount": tx.amount,
                "currency": tx.currency,
                "description": tx.description,
                "sender_name": tx.sender_name,
                "receiver_name": tx.receiver_name,
                "enriched": enriched.model_dump() if hasattr(enriched, "model_dump") else enriched.model_dump(mode="json") if hasattr(enriched, "model_dump") else enriched,
            }

            # Get prediction
            raw_score = self._ml_model.predict_from_transaction(tx_dict)

            # Convert to adjustment (ML score 0-100 -> adjustment 0-15)
            adjustment = round((raw_score / 100) * 15)
            confidence = 0.85  # Default confidence for trained model

            log.info(
                "ML model prediction",
                raw_score=raw_score,
                adjustment=adjustment,
                confidence=confidence,
            )

            return {"adjustment": adjustment, "confidence": confidence}

        except Exception as exc:
            log.warning("ML scoring failed", error=str(exc))
            return {"adjustment": 0, "confidence": 0.0}

    # ─── Risk level assignment ────────────────────────────────────────────────

    @staticmethod
    def _assign_level(score: int) -> str:
        s = settings
        if score >= s.risk_high_threshold:
            return "CRITICAL"
        elif score >= s.risk_medium_threshold:
            return "HIGH"
        elif score >= s.risk_low_threshold:
            return "MEDIUM"
        return "LOW"

