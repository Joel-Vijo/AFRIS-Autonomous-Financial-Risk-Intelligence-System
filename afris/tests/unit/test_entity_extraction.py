"""
Unit tests for Entity Extraction Agent.
Tests all 3 extraction layers independently and merged.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from agents.entity_extraction_agent import EntityExtractionAgent


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def make_tx(**kwargs) -> dict:
    base = {
        "id": "test-001",
        "sender_name": "Acme Corp Ltd",
        "receiver_name": "Phantom Holdings BVI",
        "amount": 500000.0,
        "currency": "USD",
        "description": "Payment to John Smith for consulting in Cayman Islands",
        "sender_account": "GB29NWBK60161331926819",
        "receiver_account": "",
        "timestamp": "2024-01-15T10:30:00",
        "metadata": {},
    }
    base.update(kwargs)
    return base


@pytest.fixture
def agent_rules_only():
    """Agent with only rule-based extraction (no spaCy, no LLM)."""
    return EntityExtractionAgent(use_llm=False, use_spacy=False)


# ─── Rule-based tests ─────────────────────────────────────────────────────────

class TestRuleBasedExtraction:
    def test_iban_extraction(self, agent_rules_only):
        tx = make_tx(sender_account="GB29NWBK60161331926819", receiver_account="DE89370400440532013000")
        state = {"transaction": tx, "errors": []}
        result = agent_rules_only.run(state)
        entities = result["entities"]
        assert "GB29NWBK60161331926819" in entities["ibans"]
        assert "DE89370400440532013000" in entities["ibans"]

    def test_currency_extraction(self, agent_rules_only):
        tx = make_tx(description="Transfer of EUR funds to USD account", currency="EUR")
        state = {"transaction": tx, "errors": []}
        result = agent_rules_only.run(state)
        entities = result["entities"]
        assert "EUR" in entities["currencies"]

    def test_country_extraction(self, agent_rules_only):
        tx = make_tx(description="Payment for Cayman Islands investment fund")
        state = {"transaction": tx, "errors": []}
        result = agent_rules_only.run(state)
        entities = result["entities"]
        assert "Cayman Islands" in entities["countries"]

    def test_sender_receiver_always_in_companies(self, agent_rules_only):
        tx = make_tx(sender_name="Test Corp", receiver_name="Another Ltd")
        state = {"transaction": tx, "errors": []}
        result = agent_rules_only.run(state)
        entities = result["entities"]
        assert "Test Corp" in entities["companies"]
        assert "Another Ltd" in entities["companies"]

    def test_no_false_iban(self, agent_rules_only):
        tx = make_tx(description="No accounts here, just a regular payment")
        state = {"transaction": tx, "errors": []}
        result = agent_rules_only.run(state)
        assert result["entities"]["ibans"] == []

    def test_error_captured_in_state(self):
        """Errors should be appended to state, not raised."""
        agent = EntityExtractionAgent(use_llm=False, use_spacy=False)
        # Pass invalid state (missing required field)
        result = agent({"transaction": {"id": "bad"}, "errors": []})
        # Should return state with error, not raise
        assert isinstance(result, dict)


# ─── LLM fallback tests ───────────────────────────────────────────────────────

class TestLLMExtraction:
    def test_llm_result_merged(self):
        """LLM returns persons that rule-based misses."""
        agent = EntityExtractionAgent(use_llm=True, use_spacy=False)
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content='{"persons": ["Maria Garcia"], "companies": [], "countries": ["Panama"], "ibans": [], "currencies": ["USD"]}'
        )
        agent._llm = mock_llm

        tx = make_tx(description="Maria Garcia sent funds via Panama")
        state = {"transaction": tx, "errors": []}
        result = agent.run(state)
        assert "Maria Garcia" in result["entities"]["persons"]
        assert "Panama" in result["entities"]["countries"]

    def test_llm_json_parse_failure_graceful(self):
        """If LLM returns garbage JSON, pipeline should not crash."""
        agent = EntityExtractionAgent(use_llm=True, use_spacy=False)
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="I cannot process this request.")
        agent._llm = mock_llm

        tx = make_tx(description="Some transaction description")
        state = {"transaction": tx, "errors": []}
        result = agent.run(state)
        # Should still return a valid state
        assert "entities" in result
        assert isinstance(result["entities"]["persons"], list)


# ─── Integration-style tests ──────────────────────────────────────────────────

class TestEntityBundle:
    def test_transaction_id_propagated(self, agent_rules_only):
        tx = make_tx(id="propagation-test")
        result = agent_rules_only.run({"transaction": tx, "errors": []})
        assert result["entities"]["transaction_id"] == "propagation-test"

    def test_extraction_method_set(self, agent_rules_only):
        tx = make_tx()
        result = agent_rules_only.run({"transaction": tx, "errors": []})
        assert result["entities"]["extraction_method"] == "rule_based"
