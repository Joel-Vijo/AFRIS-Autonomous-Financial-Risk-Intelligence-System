"""
Agent 2: Data Enrichment Agent
───────────────────────────────
Responsibilities:
  - Look up each extracted entity in:
      1. Simulated sanctions database (CSV, OFAC-format)
      2. OpenCorporates API (company registration data)
      3. News API (optional — headlines about the entity)
  - Attach risk_flags based on findings
  - Mark sanctions_hit, pep_hit, offshore_jurisdiction

Input:  AFRISState (uses state["entities"])
Output: AFRISState with state["enriched"] populated (EnrichedEntityBundle)
"""
from __future__ import annotations

import csv
import functools
import re
from pathlib import Path
from typing import Any

import httpx
import structlog

from agents.base_agent import BaseAgent
from api.schemas.models import (
    EnrichedEntity,
    EnrichedEntityBundle,
    EntityBundle,
)
from core.config import settings

log = structlog.get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

# Account number prefix to jurisdiction mapping
ACCOUNT_PREFIX_MAP = {
    "KY": "Cayman Islands",
    "VG": "British Virgin Islands",
    "PA": "Panama",
    "SC": "Seychelles",
    "VU": "Vanuatu",
    "BZ": "Belize",
    "WS": "Samoa",
    "MH": "Marshall Islands",
    "LI": "Liechtenstein",
    "LU": "Luxembourg",
    "MC": "Monaco",
    "AD": "Andorra",
    "NR": "Nauru",
    "NU": "Niue",
    "AI": "Anguilla",
    "TC": "Turks and Caicos",
    "BM": "Bermuda",
    "JE": "Jersey",
    "GG": "Guernsey",
    "GI": "Gibraltar",
    "MV": "Maldives",
    "CK": "Cook Islands",
}

OFFSHORE_JURISDICTIONS = {
    "Cayman Islands", "British Virgin Islands", "Panama", "Isle of Man",
    "Seychelles", "Vanuatu", "Belize", "Samoa", "Marshall Islands",
    "Liechtenstein", "Luxembourg", "Monaco", "Andorra", "Nauru",
    "Niue", "Anguilla", "Turks and Caicos", "Bermuda", "Jersey",
    "Guernsey", "Gibraltar", "Maldives", "Cook Islands",
}

HIGH_RISK_COUNTRIES = {
    "Iran", "North Korea", "Syria", "Cuba", "Venezuela", "Belarus",
    "Myanmar", "Afghanistan", "Sudan", "Libya", "Somalia", "Yemen",
    "Russia",
}

OPENCORPORATES_BASE = "https://api.opencorporates.com/v0.4"


class DataEnrichmentAgent(BaseAgent):
    name = "DataEnrichmentAgent"

    def __init__(self):
        self._sanctions_db: set[str] = set()
        self._load_sanctions()
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=5.0, follow_redirects=True)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    # ─── Sanctions loader ──────────────────────────────────────────────────────

    def _load_sanctions(self) -> None:
        """Load simulated sanctions list from CSV."""
        csv_path = Path(settings.sanctions_csv_path)
        if not csv_path.exists():
            log.warning("Sanctions CSV not found, using empty list", path=str(csv_path))
            # Seed with known sanctioned names for demo
            self._sanctions_db = {
                "shell corp bvi", "phantom holdings", "xyz offshore ltd",
                "dark money llc", "narco capital s.a.", "sanctioned entity co",
            }
            return
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("name", "").strip().lower()
                if name:
                    self._sanctions_db.add(name)
        log.info("Loaded sanctions database", count=len(self._sanctions_db))

    # ─── Main entrypoint ──────────────────────────────────────────────────────

    async def run(self, state: dict[str, Any]) -> dict[str, Any]:
        entities_data = state.get("entities")
        if not entities_data:
            log.warning("No entities to enrich, skipping")
            return {**state, "enriched": EnrichedEntityBundle(
                transaction_id=state["transaction"]["id"]
            ).model_dump()}

        entities = EntityBundle(**entities_data) if isinstance(entities_data, dict) else entities_data
        tx_data = state.get("transaction", {})
        tx_id = entities.transaction_id

        enriched_entities: list[EnrichedEntity] = []

        all_names = (
            [(n, "person") for n in entities.persons]
            + [(n, "company") for n in entities.companies]
            + [(n, "country") for n in entities.countries]
        )

        for name, etype in all_names:
            enriched = await self._enrich_entity(name, etype, tx_data)
            enriched_entities.append(enriched)

        bundle = EnrichedEntityBundle(
            transaction_id=tx_id,
            entities=enriched_entities,
            enrichment_sources=["sanctions_db", "opencorporates", "jurisdiction_lookup", "account_analysis"],
        )

        log.info(
            "Enrichment complete",
            transaction_id=tx_id,
            total_entities=len(enriched_entities),
            sanctions_hits=sum(1 for e in enriched_entities if e.sanctions_hit),
        )

        return {**state, "enriched": bundle.model_dump()}

    # ─── Entity enrichment ────────────────────────────────────────────────────

    async def _enrich_entity(self, name: str, entity_type: str) -> EnrichedEntity:
        entity = EnrichedEntity(name=name, type=entity_type)  # type: ignore[arg-type]
        flags: list[str] = []

        # 1. Sanctions check
        if self._check_sanctions(name):
            entity.sanctions_hit = True
            entity.sanctions_details = f"Name '{name}' matches entry in consolidated sanctions list."
            entity.sanctions_list = "AFRIS Consolidated Sanctions"
            flags.append("SANCTIONS_HIT")
            log.warning("Sanctions hit", name=name)

        # 2. Jurisdiction/country risk
        if entity_type in {"company", "country"}:
            jurisdiction = self._infer_jurisdiction(name)
            if jurisdiction:
                entity.jurisdiction = jurisdiction
                if jurisdiction in OFFSHORE_JURISDICTIONS:
                    flags.append(f"OFFSHORE_JURISDICTION:{jurisdiction}")
                    entity.status = "offshore"
                if jurisdiction in HIGH_RISK_COUNTRIES:
                    flags.append(f"HIGH_RISK_COUNTRY:{jurisdiction}")

        # 3. OpenCorporates lookup (companies only)
        if entity_type == "company" and settings.opencorporates_api_key:
            oc_data = await self._lookup_opencorporates(name)
            if oc_data:
                entity.registration_number = oc_data.get("company_number")
                entity.incorporation_date = oc_data.get("incorporation_date")
                entity.company_type = oc_data.get("company_type")
                entity.status = oc_data.get("current_status", "unknown").lower()
                entity.jurisdiction = oc_data.get("jurisdiction_code", "").upper()
                entity.opencorporates_url = oc_data.get("opencorporates_url")
            else:
                flags.append("NO_OPENCORPORATES_RECORD")
        elif entity_type == "company":
            # Simulated enrichment for demo mode
            oc_sim = self._simulated_opencorporates(name)
            entity.registration_number = oc_sim.get("registration_number")
            entity.incorporation_date = oc_sim.get("incorporation_date")
            entity.company_type = oc_sim.get("company_type")
            entity.status = oc_sim.get("status", "unknown")
            if not entity.registration_number:
                flags.append("MISSING_REGISTRATION")

        entity.risk_flags = flags
        entity.data_sources = ["sanctions_db", "opencorporates"]
        return entity

    # ─── Sanctions check ──────────────────────────────────────────────────────

    def _check_sanctions(self, name: str) -> bool:
        """Fuzzy sanctions check: exact match + normalized substring."""
        normalized = re.sub(r"[^a-z0-9 ]", "", name.lower().strip())
        if normalized in self._sanctions_db:
            return True
        # Substring match (catches e.g. "Narco Capital S.A. LLC")
        for entry in self._sanctions_db:
            if entry and entry in normalized:
                return True
        return False

    # ─── Jurisdiction inference ───────────────────────────────────────────────

    def _infer_jurisdiction(self, name: str) -> str | None:
        """Infer jurisdiction from common suffixes or country name presence."""
        suffix_map = {
            "BVI": "British Virgin Islands",
            "B.V.I.": "British Virgin Islands",
            "Cayman": "Cayman Islands",
            "Panama": "Panama",
            "Seychelles": "Seychelles",
            "Isle of Man": "Isle of Man",
            "Vanuatu": "Vanuatu",
        }
        for keyword, jurisdiction in suffix_map.items():
            if keyword.lower() in name.lower():
                return jurisdiction
        return None

    # ─── OpenCorporates API ───────────────────────────────────────────────────

    @functools.lru_cache(maxsize=512)
    def _lookup_opencorporates_sync(self, name: str) -> dict | None:
        """Synchronous fallback for non-async contexts (demo mode only)."""
        try:
            resp = httpx.get(
                f"{OPENCORPORATES_BASE}/companies/search",
                params={
                    "q": name,
                    "api_token": settings.opencorporates_api_key,
                    "format": "json",
                },
                timeout=5.0,
            )
            resp.raise_for_status()
            data = resp.json()
            companies = data.get("results", {}).get("companies", [])
            if companies:
                return companies[0].get("company", {})
        except Exception as exc:
            log.warning("OpenCorporates lookup failed", name=name, error=str(exc))
        return None

    async def _lookup_opencorporates(self, name: str) -> dict | None:
        """Async OpenCorporates lookup."""
        if not settings.opencorporates_api_key:
            return None

        try:
            client = await self._get_client()
            resp = await client.get(
                f"{OPENCORPORATES_BASE}/companies/search",
                params={
                    "q": name,
                    "api_token": settings.opencorporates_api_key,
                    "format": "json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            companies = data.get("results", {}).get("companies", [])
            if companies:
                return companies[0].get("company", {})
        except Exception as exc:
            log.warning("OpenCorporates lookup failed", name=name, error=str(exc))
        return None

    # ─── Simulated OpenCorporates (demo mode) ─────────────────────────────────

    @staticmethod
    def _simulated_opencorporates(name: str) -> dict:
        """Return deterministic simulated company data for demo/testing."""
        import hashlib
        seed = int(hashlib.md5(name.encode()).hexdigest(), 16)
        statuses = ["active", "dissolved", "unknown"]
        types = ["Private Limited Company", "LLC", "Inc.", "S.A.", "GmbH"]
        return {
            "registration_number": f"SIM-{seed % 9999999:07d}" if seed % 3 != 0 else None,
            "incorporation_date": f"{2000 + seed % 23}-{(seed % 12) + 1:02d}-{(seed % 28) + 1:02d}",
            "company_type": types[seed % len(types)],
            "status": statuses[seed % len(statuses)],
        }

