"""
Master evaluation runner.
Runs all three evaluations and prints a unified report.

Usage:
  python scripts/run_evaluation.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.entity_eval import (
    SAMPLE_EVAL_DATASET,
    EvalSample,
    evaluate_entity_extraction,
    print_eval_report,
)
from evaluation.risk_eval import LABELED_DATASET, evaluate_score_consistency
from orchestrator.graph import run_pipeline


async def run_entity_evaluation() -> None:
    """Run entity extraction evaluation on the sample dataset."""
    print("\n🔍 Running Entity Extraction Evaluation...")
    samples: list[EvalSample] = []

    for item in SAMPLE_EVAL_DATASET:
        tx_data = item["transaction"]
        gt = item["ground_truth"]

        # Run extraction pipeline (entities only)
        state = await run_pipeline(tx_data)
        entities = state.get("entities", {})

        prediction = {
            "persons": entities.get("persons", []),
            "companies": entities.get("companies", []),
            "countries": entities.get("countries", []),
            "ibans": entities.get("ibans", []),
            "currencies": entities.get("currencies", []),
        }

        samples.append(EvalSample(
            transaction_id=tx_data["id"],
            prediction=prediction,
            ground_truth=gt,
        ))

    results = evaluate_entity_extraction(samples)
    print_eval_report(results)


async def run_risk_consistency_evaluation() -> None:
    """Test risk score consistency for a known transaction."""
    print("\n⚖️  Running Risk Score Consistency Evaluation...")
    tx = LABELED_DATASET[0]["transaction"]
    result = await evaluate_score_consistency(tx, n_runs=3)

    print(f"\nTransaction: {result.transaction_id}")
    print(f"Scores across {len(result.scores)} runs: {result.scores}")
    print(f"Mean: {result.mean:.1f} | Std Dev: {result.std_dev:.2f}")
    print(f"Consistent (std < 2): {'✅ YES' if result.consistent else '❌ NO'}")


async def main() -> None:
    print("=" * 60)
    print("  AFRIS — EVALUATION SUITE")
    print("=" * 60)
    await run_entity_evaluation()
    await run_risk_consistency_evaluation()
    print("\n✅ Evaluation complete.\n")


if __name__ == "__main__":
    asyncio.run(main())
