"""
Batch experiment runner for AFRIS.
Compares different model configurations and rule sets to measure impact on risk scoring.

Usage:
    python mlops/experiment.py --experiment-name my_experiment --n-runs 5

This will:
  1. Run the same transactions through different configurations
  2. Collect metrics for each configuration
  3. Output comparison report
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mlops.tracking import tracker
from orchestrator.graph import run_pipeline


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    name: str
    rule_based_only: bool = False  # Skip LLM, use only rule-based scoring
    enable_enrichment: bool = True  # Include OpenCorporates/news enrichment
    low_risk_threshold: int = 25
    medium_risk_threshold: int = 50
    high_risk_threshold: int = 75
    high_amount_threshold: float = 100_000.0


@dataclass
class ExperimentResult:
    """Results from a single experiment configuration."""
    config: ExperimentConfig
    transaction_id: str
    scores: list[int]
    risk_levels: list[str]
    mean_score: float
    std_dev: float
    min_score: int
    max_score: int
    timing_ms: float


@dataclass
class ExperimentSummary:
    """Summary of experiment results for comparison."""
    experiment_name: str
    start_time: str
    end_time: str
    configurations: list[dict]
    results: list[dict] = field(default_factory=list)


def simulate_pipeline_run(
    transaction: dict,
    config: ExperimentConfig,
) -> tuple[dict[str, Any], float]:
    """
    Simulate a pipeline run with custom configuration.
    Returns (risk_result, timing_ms).
    """
    start = time.perf_counter()

    # Simulate extraction (always produces entities)
    entities = {
        "persons": ["John Doe"] if "John" in transaction.get("sender_name", "") else [],
        "companies": [transaction.get("sender_name", "")],
        "countries": [],
        "ibans": [],
        "currencies": [transaction.get("currency", "")],
    }

    # Simulate enrichment
    enriched = []
    if config.enable_enrichment:
        for name in entities["companies"]:
            enriched.append({
                "name": name,
                "type": "company",
                "jurisdiction": "US",
                "status": "active",
                "sanctions_hit": "Sanctioned" in name,
            })

    # Rule-based scoring (deterministic, no LLM)
    score = 0
    reasons = []

    # Amount-based scoring
    amount = transaction.get("amount", 0)
    if amount > config.high_amount_threshold:
        score += 30
        reasons.append("High transaction amount")
    if amount > 1_000_000:
        score += 20
        reasons.append("Very high transaction amount")

    # Offshore jurisdiction scoring
    for entity in enriched:
        if entity.get("sanctions_hit"):
            score += 50
            reasons.append("Sanctions match")
        if entity.get("jurisdiction") in ["BVI", "Cayman", "Panama", "Offshore"]:
            score += 15
            reasons.append("Offshore jurisdiction")

    # Risk level determination
    if score < config.low_risk_threshold:
        risk_level = "LOW"
    elif score < config.medium_risk_threshold:
        risk_level = "MEDIUM"
    elif score < config.high_risk_threshold:
        risk_level = "HIGH"
    else:
        risk_level = "CRITICAL"

    risk_result = {
        "risk_score": min(score, 100),
        "risk_level": risk_level,
        "rule_based_score": score,
        "llm_adjustment": 0,
        "features": [
            {"name": "amount", "score": min(amount / 10000, 50)},
            {"name": "offshore", "score": 25 if any(e.get("jurisdiction") == "Offshore" for e in enriched) else 0},
            {"name": "sanctions", "score": 50 if any(e.get("sanctions_hit") for e in enriched) else 0},
        ],
        "reasons": reasons,
    }

    elapsed = (time.perf_counter() - start) * 1000
    return risk_result, elapsed


async def run_experiment(
    experiment_name: str,
    transactions: list[dict],
    configs: list[ExperimentConfig],
    n_runs: int = 3,
) -> ExperimentSummary:
    """
    Run experiments comparing different configurations.
    Returns summary of results.
    """
    print(f"\n{'=' * 60}")
    print(f"  AFRIS Experiment: {experiment_name}")
    print(f"  Transactions: {len(transactions)}")
    print(f"  Configurations: {len(configs)}")
    print(f"  Runs per config: {n_runs}")
    print(f"{'=' * 60}\n")

    start_time = time.strftime("%Y-%m-%d %H:%M:%S")
    summary = ExperimentSummary(experiment_name=experiment_name, start_time=start_time, configurations=[])

    # Track MLflow run
    if tracker._enabled:
        mlflow_run = tracker._mlflow.start_run(run_name=experiment_name)
        mlflow_run_id = mlflow_run.info.run_id

    for config in configs:
        print(f"Running config: {config.name}")
        config_results = []

        for i, tx in enumerate(transactions):
            scores = []
            risk_levels = []
            total_timing = 0

            for run in range(n_runs):
                risk_result, timing_ms = simulate_pipeline_run(tx, config)
                scores.append(risk_result["risk_score"])
                risk_levels.append(risk_result["risk_level"])
                total_timing += timing_ms

            mean_score = statistics.mean(scores)
            std_dev = statistics.stdev(scores) if len(scores) > 1 else 0.0
            timing_avg = total_timing / n_runs

            result = ExperimentResult(
                config=config,
                transaction_id=tx.get("id", f"tx-{i}"),
                scores=scores,
                risk_levels=risk_levels,
                mean_score=mean_score,
                std_dev=std_dev,
                min_score=min(scores),
                max_score=max(scores),
                timing_ms=timing_avg,
            )
            config_results.append(result)

            # Log to MLflow if enabled
            if tracker._enabled:
                tracker._mlflow.log_metric(f"{config.name}_mean_score", mean_score)
                tracker._mlflow.log_metric(f"{config.name}_std_dev", std_dev)

        # Calculate config summary
        config_mean = statistics.mean(r.mean_score for r in config_results)
        config_std = statistics.mean(r.std_dev for r in config_results)

        summary.configurations.append({
            "name": config.name,
            "mean_score": config_mean,
            "std_dev": config_std,
            "n_transactions": len(config_results),
        })

        print(f"  Mean score: {config_mean:.1f} | Std dev: {config_std:.2f}")

    summary.end_time = time.strftime("%Y-%m-%d %H:%M:%S")

    # End MLflow run
    if tracker._enabled:
        mlflow_run.end()

    return summary


def print_experiment_report(summary: ExperimentSummary) -> None:
    """Print formatted experiment report."""
    print(f"\n{'=' * 70}")
    print(f"  EXPERIMENT REPORT: {summary.experiment_name}")
    print(f"  Start: {summary.start_time}")
    print(f"  End: {summary.end_time}")
    print(f"{'=' * 70}\n")

    print("Configuration Comparison:")
    print("-" * 70)
    print(f"{'Config Name':<25} {'Mean Score':>12} {'Std Dev':>10} {'Transactions':>12}")
    print("-" * 70)

    for config in summary.configurations:
        print(f"{config['name']:<25} {config['mean_score']:>12.1f} {config['std_dev']:>10.2f} {config['n_transactions']:>12}")

    print("-" * 70)

    # Find best configuration
    best_config = max(summary.configurations, key=lambda c: c["mean_score"])
    print(f"\nBest configuration: {best_config['name']} (highest mean score: {best_config['mean_score']:.1f})")

    print("\n" + "=" * 70)


def load_transactions(filepath: str | None = None) -> list[dict]:
    """Load transactions from JSON file or return sample data."""
    if filepath and Path(filepath).exists():
        with open(filepath) as f:
            data = json.load(f)
        return [t["transaction"] for t in data.get("transactions", [])]

    # Default sample transactions
    return [
        {
            "id": f"exp-tx-{i:03d}",
            "sender_name": f"Company {i} Ltd",
            "receiver_name": f"Receiver {i} Corp",
            "amount": 50000 + i * 10000,
            "currency": "USD",
            "description": "Test transaction for experiment",
            "sender_account": f"GB{i:020d}",
            "receiver_account": f"GB{i+1:020d}",
            "timestamp": "2024-01-01T10:00:00Z",
            "metadata": {},
        }
        for i in range(10)
    ]


async def main() -> None:
    parser = argparse.ArgumentParser(description="AFRIS Experiment Runner")
    parser.add_argument("--experiment-name", "-n", default="default",
                        help="Name for this experiment")
    parser.add_argument("--transactions", "-t", default=None,
                        help="Path to transactions JSON file")
    parser.add_argument("--n-runs", "-r", type=int, default=3,
                        help="Number of runs per transaction")
    parser.add_argument("--output", "-o", default=None,
                        help="Output file for JSON results")
    args = parser.parse_args()

    # Define configurations to compare
    configs = [
        ExperimentConfig(
            name="rules_only",
            rule_based_only=True,
            enable_enrichment=False,
            high_amount_threshold=100_000,
        ),
        ExperimentConfig(
            name="rules_enriched",
            rule_based_only=True,
            enable_enrichment=True,
            high_amount_threshold=100_000,
        ),
        ExperimentConfig(
            name="rules_conservative",
            rule_based_only=True,
            enable_enrichment=False,
            low_risk_threshold=15,
            medium_risk_threshold=35,
            high_risk_threshold=60,
            high_amount_threshold=50_000,
        ),
    ]

    # Load transactions
    transactions = load_transactions(args.transactions)

    # Run experiment
    summary = await run_experiment(
        experiment_name=args.experiment_name,
        transactions=transactions,
        configs=configs,
        n_runs=args.n_runs,
    )

    # Print report
    print_experiment_report(summary)

    # Save results if output path provided
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert dataclasses to dicts for JSON serialization
        output_data = {
            "experiment_name": summary.experiment_name,
            "start_time": summary.start_time,
            "end_time": summary.end_time,
            "configurations": summary.configurations,
            "results": [
                {
                    "transaction_id": r.transaction_id,
                    "config": r.config.name,
                    "scores": r.scores,
                    "risk_levels": r.risk_levels,
                    "mean_score": r.mean_score,
                    "std_dev": r.std_dev,
                    "min_score": r.min_score,
                    "max_score": r.max_score,
                    "timing_ms": r.timing_ms,
                }
                for r in summary.results
            ] if hasattr(summary, "results") else [],
        }

        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
