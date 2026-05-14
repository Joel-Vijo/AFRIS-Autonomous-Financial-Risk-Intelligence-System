"""
Database seeder — seeds the vector store with AML knowledge documents.
Run once before starting the API:

  python scripts/seed_vectors.py

Documents seeded:
  - AML typologies (FATF guidance)
  - Jurisdiction risk profiles
  - Regulatory requirements (SAR, CTR thresholds)
  - Sanctions list descriptions
  - PEP definitions
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.vector_store import get_vector_store

AML_KNOWLEDGE_DOCS = [
    {
        "text": (
            "OFAC SDN List: The Office of Foreign Assets Control (OFAC) administers the Specially Designated "
            "Nationals (SDN) list. Transactions with SDN-listed entities are prohibited. Financial institutions "
            "must screen all customers and counterparties against the SDN list. Violations can result in civil "
            "penalties of up to $1 million per violation. SAR filing is mandatory within 30 days of detection."
        ),
        "metadata": {"source": "OFAC", "category": "sanctions", "type": "regulatory"},
    },
    {
        "text": (
            "UN Consolidated Sanctions List: The United Nations Security Council maintains a consolidated list "
            "of individuals and entities subject to sanctions measures. This includes Al-Qaida, Taliban, and "
            "ISIL/Da'esh sanctions. Financial institutions are required to freeze assets and report to national "
            "authorities immediately upon detection of a match."
        ),
        "metadata": {"source": "UN", "category": "sanctions", "type": "regulatory"},
    },
    {
        "text": (
            "Offshore Jurisdiction Red Flags: Transactions involving entities registered in offshore financial "
            "centres (OFCs) such as the Cayman Islands, British Virgin Islands, Panama, Seychelles, Vanuatu, "
            "Belize, Isle of Man, and Marshall Islands carry elevated AML risk. These jurisdictions are commonly "
            "used for tax evasion, asset concealment, and layering in money laundering schemes. "
            "FATF Recommendation 19 requires enhanced due diligence for high-risk jurisdictions."
        ),
        "metadata": {"source": "FATF", "category": "jurisdiction", "type": "typology"},
    },
    {
        "text": (
            "Shell Company Typology: Shell companies are legal entities with no genuine business activity, "
            "used to conceal beneficial ownership and launder funds. Red flags include: no employees, "
            "registered agent as director, no physical address, registered in offshore jurisdiction, "
            "missing company registration number, recently incorporated, dissolved status. "
            "FATF Recommendation 24 requires countries to ensure adequate transparency of beneficial ownership."
        ),
        "metadata": {"source": "FATF", "category": "typology", "type": "aml"},
    },
    {
        "text": (
            "Suspicious Activity Report (SAR) Filing Requirements: Under 31 CFR 1020.320 (FinCEN), "
            "banks must file a SAR within 30 calendar days of detecting suspicious activity. "
            "Mandatory SAR triggers include: transactions of $5,000 or more involving known/suspected "
            "money laundering, structuring to evade reporting, use of the bank to facilitate criminal activity. "
            "SARs must be filed electronically via FinCEN's BSA E-Filing System."
        ),
        "metadata": {"source": "FinCEN", "category": "reporting", "type": "regulatory"},
    },
    {
        "text": (
            "Currency Transaction Report (CTR) Requirements: Financial institutions must file a CTR "
            "for any cash transaction exceeding $10,000 in a single business day (31 CFR 1010.311). "
            "This applies to deposits, withdrawals, exchanges, and transfers. Structuring transactions "
            "below the $10,000 threshold to avoid CTR filing is illegal (smurfing) and itself a federal crime "
            "under 31 USC 5324, with penalties of up to 5 years imprisonment."
        ),
        "metadata": {"source": "FinCEN", "category": "reporting", "type": "regulatory"},
    },
    {
        "text": (
            "Politically Exposed Persons (PEPs): PEPs are individuals who hold or have held prominent public "
            "positions, such as heads of state, senior politicians, senior government officials, judicial or "
            "military officials, senior executives of state-owned corporations, or important political party "
            "officials. Financial institutions must apply enhanced due diligence (EDD) to PEPs, including "
            "their family members and close associates. FATF Recommendation 12 provides the international standard."
        ),
        "metadata": {"source": "FATF", "category": "pep", "type": "regulatory"},
    },
    {
        "text": (
            "Layering in Money Laundering: Layering is the second stage of money laundering, following "
            "placement. It involves moving funds through a complex series of financial transactions to "
            "distance the money from its criminal source. Common layering techniques include: "
            "wire transfers to multiple jurisdictions, conversion between asset types (cash to crypto to real estate), "
            "use of shell companies and trusts, round-tripping funds through offshore accounts. "
            "Unusual transaction patterns, circular fund flows, and excessive wire transfers are red flags."
        ),
        "metadata": {"source": "FATF", "category": "typology", "type": "aml"},
    },
    {
        "text": (
            "High-Risk Countries: The FATF maintains a list of jurisdictions under increased monitoring "
            "and those subject to a call for action (black list). High-risk jurisdictions include: "
            "Iran, North Korea, Myanmar, Syria, and others with strategic AML/CFT deficiencies. "
            "Transactions involving these countries require enhanced due diligence. "
            "Under FATF Recommendation 19, countermeasures may include refusing business, enhanced reporting, "
            "and limiting correspondent banking relationships."
        ),
        "metadata": {"source": "FATF", "category": "jurisdiction", "type": "regulatory"},
    },
    {
        "text": (
            "Trade-Based Money Laundering (TBML): TBML involves disguising the proceeds of crime through "
            "international trade transactions. Red flags include: over- or under-invoicing of goods/services, "
            "multiple invoicing for the same goods, falsely described goods or services, "
            "payments inconsistent with normal trade patterns, transactions involving free trade zones. "
            "FATF Guidance on TBML (2006, updated 2021) provides typologies and mitigation strategies."
        ),
        "metadata": {"source": "FATF", "category": "typology", "type": "aml"},
    },
]


def main() -> None:
    print("Seeding vector store with AML knowledge documents...")
    store = get_vector_store()
    texts = [doc["text"] for doc in AML_KNOWLEDGE_DOCS]
    metadatas = [doc["metadata"] for doc in AML_KNOWLEDGE_DOCS]
    store.add_documents(texts, metadatas)
    print(f"✅ Seeded {len(texts)} documents into vector store.")


if __name__ == "__main__":
    main()
