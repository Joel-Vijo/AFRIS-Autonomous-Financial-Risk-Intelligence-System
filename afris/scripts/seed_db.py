"""
Seed database script for AFRIS.
Populates PostgreSQL with sample transaction data for local development and testing.

Usage:
    python scripts/seed_db.py [--clear] [--count N]

Options:
    --clear    Clear existing data before seeding
    --count N  Number of transactions to generate (default: 50)
"""
from __future__ import annotations

import argparse
import asyncio
import random
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
sys_path = str(Path(__file__).parent.parent)
import sys
sys.path.insert(0, sys_path)

from core.database import engine, get_db_session
from models.orm_models import AnalysisJobModel, AuditReportModel, TransactionModel
from core.config import settings


# Sample data pools
SENDER_NAMES = [
    "Acme Corp Ltd", "Deutsche Bank AG", "Tech Startup Inc", "John Doe",
    "Sarah Johnson", "Michael Chen", "Global Trading Ltd", "Medical Center PLC",
    "University of London", "Amazon Inc", "Starbucks Corporation", "Netflix Inc",
    "Microsoft Corporation", "Google LLC", "Apple Inc", "Tesla Inc",
    "Walmart Inc", "JPMorgan Chase", "Goldman Sachs", "BlackRock Inc",
]

RECEIVER_NAMES = [
    "Phantom Holdings BVI", "Shell Corp BVI", "Tech Solutions GmbH",
    "Cloud Services LLC", "Local Business Inc", "Offshore Assets GmbH",
    "Commodity Exports S.A.", "Secretholding PA", "Offshore Wealth Trust",
    "Crypto Exchange Ltd", "Financial Services Ltd", "Legal Services PLC",
    "Academic Press Ltd", "Logistics Services Ltd", "Food Supplies Inc",
    "Medical Equipment Inc", "Coffee Beans Ltd", "SaaS Platform Inc",
    "Content Providers Ltd", "Data Services Corp",
]

CURRENCIES = ["USD", "EUR", "GBP", "CHF", "CAD", "AUD", "JPY"]
DESCRIPTIONS = [
    "Payment for consulting services",
    "Wire transfer for investment",
    "Monthly subscription renewal",
    "Invoice payment for services",
    "Transfer for goods delivery",
    "Loan repayment",
    "Donation to charity",
    "Contract payment",
    "Commission payment",
    "Advance payment for services",
]

OFFSHORE_SENDERS = [
    "Shell Corp BVI", "Offshore Holdings Ltd", "BVI Corp Ltd",
    "Panama Holdings S.A.", "Cayman Investments Ltd",
]

OFFSHORE_RECEIVERS = [
    "Phantom Holdings BVI", "Dark Money LLC", "Narco Capital S.A.",
    "Secret Holding PA", "Offshore Trust VG",
]


def generate_random_transaction(index: int, is_high_risk: bool = False) -> TransactionModel:
    """Generate a random transaction."""
    tx_id = f"TXN-{index:06d}"

    if is_high_risk:
        sender = random.choice(OFFSHORE_SENDERS)
        receiver = random.choice(OFFSHORE_RECEIVERS)
        amount = random.uniform(500000, 10000000)
        currency = "USD"
        description = random.choice([
            "Large offshore transfer",
            "High value investment",
            "Urgent wire transfer",
            "Offshore asset transfer",
        ])
        sender_account = ""
        receiver_account = ""
    else:
        sender = random.choice(SENDER_NAMES)
        receiver = random.choice(RECEIVER_NAMES)
        amount = random.uniform(100, 500000)
        currency = random.choice(CURRENCIES)
        description = random.choice(DESCRIPTIONS)
        sender_account = f"GB{random.randint(100000000000000000, 999999999999999999)}"
        receiver_account = f"GB{random.randint(100000000000000000, 999999999999999999)}"

    # Generate timestamp in past 6 months
    now = datetime.utcnow()
    days_ago = random.randint(1, 180)
    hours_ago = random.randint(0, 23)
    minutes_ago = random.randint(0, 59)
    timestamp = now - timedelta(days=days_ago, hours=hours_ago, minutes=minutes_ago)

    return TransactionModel(
        id=tx_id,
        sender_name=sender,
        receiver_name=receiver,
        amount=round(amount, 2),
        currency=currency,
        description=description,
        sender_account=sender_account,
        receiver_account=receiver_account,
        timestamp=timestamp,
        metadata_json={
            "source": random.choice(["wire_transfer", "subscription", "invoice", "donation"]),
            "channel": random.choice(["online", "corporate", "mobile_app", "advisor"]),
        },
    )


def generate_transactions(count: int, high_risk_ratio: float = 0.15) -> list[TransactionModel]:
    """Generate a list of transactions."""
    transactions = []
    high_risk_count = int(count * high_risk_ratio)

    for i in range(count):
        is_high_risk = i < high_risk_count
        tx = generate_random_transaction(i + 1, is_high_risk)
        transactions.append(tx)

    return transactions


async def seed_database(clear_existing: bool = False, count: int = 50) -> None:
    """Seed the database with sample transactions."""
    from core.database import init_db
    await init_db()

    async with engine.begin() as conn:
        if clear_existing:
            print("Clearing existing data...")
            await conn.run_sync(
                lambda session: session.execute(
                    AuditReportModel.__table__.delete()
                )
            )
            await conn.run_sync(
                lambda session: session.execute(
                    AnalysisJobModel.__table__.delete()
                )
            )
            await conn.run_sync(
                lambda session: session.execute(
                    TransactionModel.__table__.delete()
                )
            )
            await conn.commit()
            print("Existing data cleared.")

    async with get_db_session() as session:
        print(f"Generating {count} transactions...")
        transactions = generate_transactions(count)

        session.add_all(transactions)
        await session.commit()

        print(f"Added {len(transactions)} transactions")

        # Also create analysis jobs for each transaction
        jobs = []
        for tx in transactions:
            job = AnalysisJobModel(
                transaction_id=tx.id,
                status="completed",
                current_stage="done",
                priority="normal",
                progress_pct=100,
                error_message=None,
            )
            jobs.append(job)

        session.add_all(jobs)
        await session.commit()

        print(f"Added {len(jobs)} analysis jobs")

        # Create audit reports for high-risk transactions
        high_risk_count = int(count * 0.15)
        reports = []
        for i, job in enumerate(jobs[:high_risk_count]):
            report = AuditReportModel(
                id=f"RPT-{i+1:06d}",
                job_id=job.id,
                transaction_id=transactions[i].id,
                risk_score=random.randint(60, 100),
                risk_level="HIGH" if random.random() > 0.5 else "CRITICAL",
                executive_summary="This transaction has been flagged for potential sanctions violation.",
                entity_analysis="Entities involved include offshore jurisdictions.",
                risk_factors_json=[
                    {"name": "offshore_jurisdiction", "score": 25, "weight": 1},
                    {"name": "high_amount", "score": 25, "weight": 1},
                    {"name": "sanctions_match", "score": 50, "weight": 2},
                ],
                regulatory_references_json=["FATF Recommendation 7", "OFAC Guidelines"],
                recommended_actions_json=[
                    "Submit SAR (Suspicious Activity Report)",
                    "Freeze transaction pending review",
                    "Contact compliance officer",
                ],
                full_report_text="Full risk assessment report generated.",
                entities_json={},
                risk_assessment_json={},
            )
            reports.append(report)

        if reports:
            session.add_all(reports)
            await session.commit()
            print(f"Added {len(reports)} audit reports")

        print("\nSeed completed successfully!")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Seed AFRIS database")
    parser.add_argument("--clear", action="store_true", help="Clear existing data")
    parser.add_argument("--count", type=int, default=50, help="Number of transactions")
    args = parser.parse_args()

    print("=" * 60)
    print("  AFRIS — Database Seeder")
    print("=" * 60)
    print(f"Clear existing: {args.clear}")
    print(f"Transaction count: {args.count}")
    print()

    await seed_database(clear_existing=args.clear, count=args.count)


if __name__ == "__main__":
    asyncio.run(main())
