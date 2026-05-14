"""
Agent 1: Entity Extraction Agent
─────────────────────────────────
Responsibilities:
  - Extract persons, companies, countries, IBANs, and currencies
    from raw transaction fields (sender/receiver names + description).
  - Strategy: Hybrid
      1. Fast rule/regex pass (IBANs, currencies, country names)
      2. spaCy NER for persons and organisations (no API cost)
      3. LLM fallback for ambiguous/complex descriptions

Input:  AFRISState (uses state["transaction"])
Output: AFRISState with state["entities"] populated (EntityBundle)
"""
from __future__ import annotations

import re
from typing import Any

import structlog

from agents.base_agent import BaseAgent
from api.schemas.models import EntityBundle, RawEntity, TransactionRecord
from core.config import settings
from core.llm_client import get_llm_client, parse_json_response
from langchain_core.messages import HumanMessage, SystemMessage

log = structlog.get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

IBAN_REGEX = re.compile(
    r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}([A-Z0-9]?){0,16}\b"
)

CURRENCY_CODES = {
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "HKD", "SGD",
    "NOK", "SEK", "DKK", "NZD", "MXN", "BRL", "CNY", "INR", "RUB",
    "ZAR", "AED", "SAR", "KWD", "QAR", "BHD", "OMR", "EGP",
}

COUNTRY_NAMES = {
    "United States", "USA", "United Kingdom", "UK", "Germany", "France",
    "Switzerland", "Cayman Islands", "British Virgin Islands", "Panama",
    "Isle of Man", "Seychelles", "Vanuatu", "Belize", "Samoa",
    "Marshall Islands", "Liechtenstein", "Luxembourg", "Monaco",
    "Singapore", "Hong Kong", "Dubai", "UAE", "Russia", "China",
    "Iran", "North Korea", "Syria", "Cuba", "Venezuela", "Belarus",
    "Myanmar", "Afghanistan", "Sudan", "Libya", "Somalia",
}

ENTITY_EXTRACTION_SYSTEM_PROMPT = """You are a financial compliance analyst specialising in AML (Anti-Money Laundering).

Extract all named entities from the transaction data provided.
Return a JSON object with EXACTLY these keys:
  - "persons"   : list of individual person names (strings)
  - "companies" : list of company / organisation names (strings)
  - "countries" : list of country or territory names (strings)
  - "ibans"     : list of IBAN numbers (strings)
  - "currencies": list of ISO 4217 currency codes (strings)

Rules:
  - Only extract entities EXPLICITLY mentioned — do not infer or hallucinate.
  - Normalize company suffixes (e.g., "Ltd.", "LLC", "GmbH") but keep in name.
  - If a field has no entities, return an empty list [].
  - Do NOT include the sender/receiver names already provided in the structured fields
    UNLESS they also appear inside the description text.
"""


class EntityExtractionAgent(BaseAgent):
    name = "EntityExtractionAgent"

    def __init__(self, use_llm: bool = True, use_spacy: bool = True):
        self._use_llm = use_llm
        self._use_spacy = use_spacy
        self._nlp = None
        self._llm = None

        if use_spacy:
            self._load_spacy()
        if use_llm:
            try:
                self._llm = get_llm_client()
            except Exception as exc:
                log.warning("LLM initialization failed, proceeding without LLM", error=str(exc))

    # ─── spaCy loader (lazy) ──────────────────────────────────────────────────

    def _load_spacy(self) -> None:
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
            log.info("spaCy model loaded", model="en_core_web_sm")
        except OSError:
            log.warning(
                "spaCy model 'en_core_web_sm' not found. "
                "Run: python -m spacy download en_core_web_sm"
            )
            self._nlp = None

    # ─── Main entrypoint ──────────────────────────────────────────────────────

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        tx_data = state["transaction"]
        tx = TransactionRecord(**tx_data) if isinstance(tx_data, dict) else tx_data

        log.info("Extracting entities", transaction_id=tx.id)

        # 1. Rule-based extraction (always runs — zero cost, zero latency)
        rule_entities = self._rule_based_extract(tx)

        # 2. spaCy NER on description + names
        spacy_entities: list[RawEntity] = []
        if self._nlp:
            spacy_entities = self._spacy_extract(tx)

        # 3. LLM extraction on description (only if description is non-trivial)
        llm_result: dict = {}
        if self._use_llm and self._llm and len(tx.description.strip()) > 20:
            llm_result = self._llm_extract(tx)

        # 4. Merge all sources
        bundle = self._merge(tx, rule_entities, spacy_entities, llm_result)

        log.info(
            "Entity extraction complete",
            transaction_id=tx.id,
            persons=len(bundle.persons),
            companies=len(bundle.companies),
        )

        return {**state, "entities": bundle.model_dump()}

    # ─── Rule-based (regex + lookup) ──────────────────────────────────────────

    def _rule_based_extract(self, tx: TransactionRecord) -> dict:
        combined_text = f"{tx.sender_name} {tx.receiver_name} {tx.description} {tx.sender_account} {tx.receiver_account}"

        ibans = list({m.group() for m in IBAN_REGEX.finditer(combined_text.upper())})
        currencies = list({c for c in CURRENCY_CODES if re.search(rf"\b{c}\b", combined_text.upper())})
        countries = list({c for c in COUNTRY_NAMES if c.lower() in combined_text.lower()})

        return {"ibans": ibans, "currencies": currencies, "countries": countries}

    # ─── spaCy NER ────────────────────────────────────────────────────────────

    def _spacy_extract(self, tx: TransactionRecord) -> list[RawEntity]:
        text = f"{tx.sender_name}. {tx.receiver_name}. {tx.description}"
        doc = self._nlp(text)
        entities: list[RawEntity] = []
        for ent in doc.ents:
            label = getattr(ent, "label_", None) or getattr(ent, "label", None)
            if label in {"PERSON", "ORG", "GPE", "LOC", "NORP"}:
                entities.append(
                    RawEntity(
                        text=ent.text.strip(),
                        label=label,
                        confidence=0.85,
                        start=ent.start_char,
                        end=ent.end_char,
                    )
                )
        return entities

    # ─── LLM extraction ───────────────────────────────────────────────────────

    def _llm_extract(self, tx: TransactionRecord) -> dict:
        user_prompt = f"""Transaction Details:
Sender: {tx.sender_name}
Receiver: {tx.receiver_name}
Amount: {tx.amount} {tx.currency}
Description: {tx.description}
Sender Account: {tx.sender_account}
Receiver Account: {tx.receiver_account}

Extract all entities and return ONLY valid JSON with this exact structure:
{{
  "persons": ["name1", "name2"],
  "companies": ["company1", "company2"],
  "countries": ["country1", "country2"],
  "ibans": ["iban1", "iban2"],
  "currencies": ["currency1", "currency2"]
}}

Return only the JSON object, no other text or explanation."""

        messages = [
            SystemMessage(content=ENTITY_EXTRACTION_SYSTEM_PROMPT),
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
                return parse_json_response(response.content)
                
        except TimeoutError:
            log.warning("LLM extraction timed out, falling back to rule-based + spaCy only")
            return {}
        except Exception as exc:
            log.warning("LLM extraction failed, falling back to rule-based + spaCy only", error=str(exc))
            return {}

    # ─── Merge ────────────────────────────────────────────────────────────────

    def _merge(
        self,
        tx: TransactionRecord,
        rule: dict,
        spacy_ents: list[RawEntity],
        llm: dict,
    ) -> EntityBundle:
        # From spaCy
        persons: set[str] = set()
        companies: set[str] = set()
        countries: set[str] = set(rule.get("countries", []))

        for ent in spacy_ents:
            if ent.label == "PERSON":
                persons.add(ent.text)
            elif ent.label == "ORG":
                companies.add(ent.text)
            elif ent.label in {"GPE", "LOC", "NORP"}:
                countries.add(ent.text)

        # From LLM (takes precedence for persons/companies)
        for p in llm.get("persons", []):
            persons.add(p)
        for c in llm.get("companies", []):
            companies.add(c)
        for c in llm.get("countries", []):
            countries.add(c)

        # Always include sender/receiver as entities
        companies.add(tx.sender_name)
        companies.add(tx.receiver_name)

        ibans = list(set(rule.get("ibans", []) + llm.get("ibans", [])))
        currencies = list(set(rule.get("currencies", []) + llm.get("currencies", [tx.currency])))

        return EntityBundle(
            transaction_id=tx.id,
            persons=sorted(persons),
            companies=sorted(companies),
            countries=sorted(countries),
            ibans=ibans,
            currencies=currencies,
            raw_entities=spacy_ents,
            extraction_method="hybrid" if (self._nlp or self._llm) else "rule_based",
        )

