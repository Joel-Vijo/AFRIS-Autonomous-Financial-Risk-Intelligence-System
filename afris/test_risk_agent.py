#!/usr/bin/env python
"""Smoke test for risk scoring agent."""
from datetime import datetime
from api.schemas.models import TransactionRecord, EntityBundle, EnrichedEntityBundle, EnrichedEntity
from agents.risk_scoring_agent import RiskScoringAgent

# Create a sample transaction
tx = TransactionRecord(
    id="test-tx-002",
    sender_name="ABC Corp Ltd",
    receiver_name="Phantom Holdings BVI",
    amount=250000.0,
    currency="USD",
    timestamp=datetime.utcnow(),
)

# Create mock entities and enrichment results
entities = EntityBundle(
    transaction_id="test-tx-002",
    persons=[],
    companies=["ABC Corp Ltd", "Phantom Holdings BVI"],
    countries=["BVI"],
    ibans=[],
    currencies=["USD"],
)

enriched = EnrichedEntityBundle(
    transaction_id="test-tx-002",
    entities=[
        EnrichedEntity(name="ABC Corp Ltd", type="company", jurisdiction="UK", status="active"),
        EnrichedEntity(name="Phantom Holdings BVI", type="company", jurisdiction="BVI", status="active"),
    ],
)

# Test risk scoring agent
print("=== Testing RiskScoringAgent ===")
agent = RiskScoringAgent(use_llm=False, use_rag=False, use_ml=False)  # Disable LLM, RAG, and ML for speed
state = {
    "transaction": tx.model_dump(),
    "entities": entities.model_dump(),
    "enriched": enriched.model_dump(),
    "errors": [],
}

try:
    result = agent.run(state)
    if "errors" in result and result["errors"]:
        print("FAIL: Agent reported errors:")
        for err in result["errors"]:
            print(f"  - {err}")
        exit(1)
    else:
        print("PASS: Risk scoring completed without errors")
        risk = result.get("risk")
        if risk:
            print(f"  Risk Score: {risk.get('risk_score')}")
            print(f"  Risk Level: {risk.get('risk_level')}")
        exit(0)
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
