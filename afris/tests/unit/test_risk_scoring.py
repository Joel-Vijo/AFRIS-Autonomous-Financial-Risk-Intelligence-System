"""
Unit tests for Risk Scoring Agent.
Tests rule-based feature scoring, level assignment, and LLM integration.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock


def make_tx(amount: float = 500_000.0, currency: str = "USD", description: str = "Test") -> dict:
    return {
        "id": "risk-test-001",
        "sender_name": "Sender Co",
        "receiver_name": "Receiver Inc",
        "amount": amount,
        "currency": currency,
        "description": description,
        "sender_account": "",
        "receiver_account": "",
        "timestamp": "2024-01-15T10:30:00",
        "metadata": {},
    }


def make_enriched(
    sanctions_hit: bool = False,
    jurisdiction: str | None = None,
    status: str = "active",
    flags: list | None = None,
) -> dict:
    return {
        "transaction_id": "risk-test-001",
        "entities": [
            {
                "name": "Test Entity",
                "type": "company",
                "jurisdiction": jurisdiction,
                "registration_number": "12345",
                "incorporation_date": "2020-01-01",
                "company_type": "LLC",
                "status": status,
                "sanctions_hit": sanctions_hit,
                "sanctions_details": "Matched" if sanctions_hit else None,
                "sanctions_list": "OFAC" if sanctions_hit else None,
                "pep_hit": False,
                "news_summary": None,
                "opencorporates_url": None,
                "risk_flags": flags or [],
                "data_sources": ["test"],
            }
        ],
        "enrichment_sources": ["test"],
        "enriched_at": "2024-01-15T10:30:00",
    }


@pytest.fixture
def agent():
    from agents.risk_scoring_agent import RiskScoringAgent
    return RiskScoringAgent(use_llm=False, use_rag=False)


class TestRuleBasedScoring:
    def test_sanctions_hit_adds_40(self, agent):
        state = {
            "transaction": make_tx(),
            "enriched": make_enriched(sanctions_hit=True),
            "errors": [],
        }
        result = agent.run(state)
        risk = result["risk"]
        assert risk["rule_based_score"] >= 40
        assert "sanctions_hit" in risk["triggered_flags"]

    def test_offshore_jurisdiction_adds_20(self, agent):
        state = {
            "transaction": make_tx(),
            "enriched": make_enriched(jurisdiction="Cayman Islands"),
            "errors": [],
        }
        result = agent.run(state)
        risk = result["risk"]
        assert risk["rule_based_score"] >= 20
        assert "offshore_jurisdiction" in risk["triggered_flags"]

    def test_very_high_amount_adds_15(self, agent):
        state = {
            "transaction": make_tx(amount=2_000_000),
            "enriched": make_enriched(),
            "errors": [],
        }
        result = agent.run(state)
        risk = result["risk"]
        assert risk["rule_based_score"] >= 15
        assert "very_high_amount" in risk["triggered_flags"]

    def test_high_amount_adds_10(self, agent):
        state = {
            "transaction": make_tx(amount=150_000),
            "enriched": make_enriched(),
            "errors": [],
        }
        result = agent.run(state)
        risk = result["risk"]
        assert "high_amount" in risk["triggered_flags"]

    def test_low_risk_clean_transaction(self, agent):
        state = {
            "transaction": make_tx(amount=500),
            "enriched": make_enriched(),
            "errors": [],
        }
        result = agent.run(state)
        risk = result["risk"]
        assert risk["risk_level"] == "LOW"
        assert risk["risk_score"] < 25

    def test_critical_sanctions_offshore_combined(self, agent):
        state = {
            "transaction": make_tx(amount=2_000_000),
            "enriched": make_enriched(sanctions_hit=True, jurisdiction="Cayman Islands"),
            "errors": [],
        }
        result = agent.run(state)
        risk = result["risk"]
        assert risk["risk_level"] == "CRITICAL"
        assert risk["risk_score"] >= 75

    def test_score_capped_at_100(self, agent):
        # All features triggered
        state = {
            "transaction": make_tx(amount=5_000_000),
            "enriched": make_enriched(
                sanctions_hit=True,
                jurisdiction="Cayman Islands",
                status="dissolved",
                flags=["MISSING_REGISTRATION", "HIGH_RISK_COUNTRY:Iran"],
            ),
            "errors": [],
        }
        result = agent.run(state)
        assert result["risk"]["risk_score"] <= 100

    def test_risk_level_assignment(self, agent):
        cases = [
            (10, "LOW"),
            (35, "MEDIUM"),
            (60, "HIGH"),
            (80, "CRITICAL"),
        ]
        for score, expected_level in cases:
            computed = agent._assign_level(score)
            assert computed == expected_level, f"Score {score} → expected {expected_level}, got {computed}"


class TestRiskFeatureBreakdown:
    def test_features_list_populated(self, agent):
        state = {
            "transaction": make_tx(amount=500_000),
            "enriched": make_enriched(sanctions_hit=True),
            "errors": [],
        }
        result = agent.run(state)
        features = result["risk"]["features"]
        assert len(features) > 0
        feature_names = [f["name"] for f in features]
        assert "sanctions_hit" in feature_names

    def test_non_triggered_features_have_zero_contribution(self, agent):
        state = {
            "transaction": make_tx(amount=500),
            "enriched": make_enriched(),
            "errors": [],
        }
        result = agent.run(state)
        for feature in result["risk"]["features"]:
            if not feature["triggered"]:
                assert feature["score_contribution"] == 0
