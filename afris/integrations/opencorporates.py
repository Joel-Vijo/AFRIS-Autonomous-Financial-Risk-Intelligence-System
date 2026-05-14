"""
OpenCorporates API integration.
Provides company lookup with caching, retry logic, and graceful fallback.
"""
from __future__ import annotations

import functools
import time
from typing import Any

import httpx
import structlog

from core.config import settings

log = structlog.get_logger(__name__)

BASE_URL = "https://api.opencorporates.com/v0.4"
REQUEST_TIMEOUT = 8.0
MAX_RETRIES = 3


class OpenCorporatesClient:
    """
    Async-capable OpenCorporates API client.
    Falls back to simulated data when API key is not configured.
    """

    def __init__(self):
        self._api_key = settings.opencorporates_api_key
        self._demo_mode = not bool(self._api_key)
        if self._demo_mode:
            log.warning("OpenCorporates running in DEMO mode — no API key configured")
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def search_company(self, name: str, jurisdiction: str | None = None) -> dict | None:
        """
        Search OpenCorporates for a company by name.
        Returns the top result or None.
        """
        if self._demo_mode:
            return self._simulate(name)

        params: dict[str, Any] = {
            "q": name,
            "api_token": self._api_key,
            "format": "json",
        }
        if jurisdiction:
            params["jurisdiction_code"] = jurisdiction.lower()

        client = await self._get_client()

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = await client.get(
                    f"{BASE_URL}/companies/search",
                    params=params,
                )
                resp.raise_for_status()
                data = resp.json()
                companies = data.get("results", {}).get("companies", [])
                if companies:
                    return companies[0].get("company", {})
                return None

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:  # Rate limited
                    log.warning("OpenCorporates rate limited, backing off", attempt=attempt)
                    time.sleep(2 ** attempt)
                else:
                    log.warning(
                        "OpenCorporates HTTP error",
                        status=exc.response.status_code,
                        name=name,
                    )
                    return None
            except Exception as exc:
                log.warning("OpenCorporates request failed", error=str(exc), attempt=attempt)
                if attempt == MAX_RETRIES:
                    return None
                time.sleep(1)

        return None

    @staticmethod
    @functools.lru_cache(maxsize=1024)
    def _simulate(name: str) -> dict:
        """Deterministic simulation for testing without API keys."""
        import hashlib
        seed = int(hashlib.md5(name.encode()).hexdigest(), 16)
        jurisdictions = ["gb", "us", "de", "ky", "vg", "pa", "sc"]
        statuses = ["Active", "Dissolved", "Active", "Active", "Dissolved"]
        types = ["Private Limited Company", "LLC", "Inc.", "S.A.", "GmbH", "Ltd."]
        jur = jurisdictions[seed % len(jurisdictions)]

        return {
            "name": name,
            "company_number": f"SIM{seed % 9999999:07d}" if seed % 4 != 0 else None,
            "jurisdiction_code": jur,
            "incorporation_date": f"{2000 + seed % 23}-{(seed % 12) + 1:02d}-01",
            "current_status": statuses[seed % len(statuses)],
            "company_type": types[seed % len(types)],
            "opencorporates_url": f"https://opencorporates.com/companies/{jur}/{seed % 9999999:07d}",
        }

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


# Singleton
opencorporates = OpenCorporatesClient()
