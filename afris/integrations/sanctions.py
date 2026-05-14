"""
Sanctions data integration.
Supports:
  1. Local CSV (OFAC-format) — always available offline
  2. Simulated in-memory dataset for demo/testing
  3. Extensible to real-time OFAC/UN API feeds
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import structlog

from core.config import settings

log = structlog.get_logger(__name__)

# Built-in simulated sanctions dataset for demo mode
SIMULATED_SANCTIONS = [
    {"name": "Shell Corp BVI", "list": "AFRIS-Demo", "reason": "Known shell company"},
    {"name": "Phantom Holdings Ltd", "list": "AFRIS-Demo", "reason": "Fictitious entity"},
    {"name": "Narco Capital S.A.", "list": "AFRIS-Demo", "reason": "Drug trafficking"},
    {"name": "Dark Money LLC", "list": "AFRIS-Demo", "reason": "Illicit finance"},
    {"name": "XYZ Offshore Fund", "list": "AFRIS-Demo", "reason": "Tax evasion"},
    {"name": "Sanctioned Entity Co", "list": "UN-Consolidated", "reason": "Terrorism financing"},
    {"name": "Corrupt Officials Group", "list": "OFAC-SDN", "reason": "Corruption"},
    {"name": "Money Launderers Inc", "list": "OFAC-SDN", "reason": "Money laundering"},
]


class SanctionsDatabase:
    """
    In-memory sanctions index built from CSV or simulated dataset.
    Provides fast normalized lookups with fuzzy matching.
    """

    def __init__(self):
        self._index: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        csv_path = Path(settings.sanctions_csv_path)
        if csv_path.exists():
            self._load_from_csv(csv_path)
        else:
            self._load_simulated()

    def _load_from_csv(self, path: Path) -> None:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("name", "").strip()
                if name:
                    key = self._normalize(name)
                    self._index[key] = {
                        "name": name,
                        "list": row.get("list", "unknown"),
                        "reason": row.get("reason", ""),
                        "date_added": row.get("date_added", ""),
                    }
        log.info("Loaded sanctions from CSV", count=len(self._index), path=str(path))

    def _load_simulated(self) -> None:
        for entry in SIMULATED_SANCTIONS:
            key = self._normalize(entry["name"])
            self._index[key] = entry
        log.info("Loaded simulated sanctions dataset", count=len(self._index))

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"[^a-z0-9 ]", "", name.lower().strip())

    def check(self, name: str) -> dict | None:
        """
        Returns sanctions entry if name matches, else None.
        Checks: exact normalized match + substring containment.
        """
        normalized = self._normalize(name)
        # Exact match
        if normalized in self._index:
            return self._index[normalized]
        # Substring match (catches e.g. "Narco Capital S.A. Holdings LLC")
        for key, entry in self._index.items():
            if key and key in normalized:
                return entry
        return None

    def get_all(self) -> list[dict]:
        return list(self._index.values())

    def add_entry(self, name: str, list_name: str, reason: str) -> None:
        key = self._normalize(name)
        self._index[key] = {"name": name, "list": list_name, "reason": reason}


# Singleton
sanctions_db = SanctionsDatabase()
