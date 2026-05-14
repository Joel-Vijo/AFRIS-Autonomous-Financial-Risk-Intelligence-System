"""
Pytest configuration and shared fixtures.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop shared across the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_llm():
    """Mock LLM client that returns configurable JSON responses."""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(
        content='{"persons": [], "companies": [], "countries": [], "ibans": [], "currencies": []}'
    )
    return llm


@pytest.fixture
def sample_transaction() -> dict:
    return {
        "id": "test-tx-001",
        "sender_name": "Acme Corp Ltd",
        "receiver_name": "Phantom Holdings BVI",
        "amount": 500_000.0,
        "currency": "USD",
        "description": "Payment for consulting services in Cayman Islands",
        "sender_account": "GB29NWBK60161331926819",
        "receiver_account": "",
        "timestamp": "2024-01-15T10:30:00",
        "metadata": {},
    }


@pytest.fixture
def high_risk_transaction() -> dict:
    return {
        "id": "test-tx-high",
        "sender_name": "Narco Capital S.A.",
        "receiver_name": "Shell Corp BVI",
        "amount": 3_000_000.0,
        "currency": "USD",
        "description": "Investment in Panama real estate fund",
        "sender_account": "",
        "receiver_account": "",
        "timestamp": "2024-01-17T14:00:00",
        "metadata": {},
    }
