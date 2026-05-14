#!/usr/bin/env python
"""Smoke test for entity extraction agent."""
from datetime import datetime
from api.schemas.models import TransactionRecord, EntityBundle
from agents.entity_extraction_agent import EntityExtractionAgent

# Create a sample transaction
tx = TransactionRecord(
    id="test-tx-001",
    sender_name="ABC Corp Ltd",
    receiver_name="Phantom Holdings BVI",
    amount=250000.0,
    currency="USD",
    description="Offshore asset transfer for investment purposes",
    sender_account="GB29NWBK60161331926819",
    receiver_account="VG12BANK1234567890",
    timestamp=datetime.utcnow(),
)

# Test entity extraction agent
print("=== Testing EntityExtractionAgent ===")
agent = EntityExtractionAgent(use_llm=False, use_spacy=True)
state = {
    "transaction": tx.model_dump(),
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
        print("PASS: Entity extraction completed without errors")
        entities = result.get("entities")
        if entities:
            bundle = EntityBundle(**entities)
            print(f"  Extracted {len(bundle.persons)} persons, {len(bundle.companies)} companies, {len(bundle.countries)} countries")
        exit(0)
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
