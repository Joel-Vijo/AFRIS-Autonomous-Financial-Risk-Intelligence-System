"""
Risk Scoring Evaluation
────────────────────────
Evaluates:
  1. Score Consistency  — same input → same output across N runs
  2. Calibration        — predicted risk level vs. human labels (Cohen's Kappa)
  3. Discrimination     — AUC-ROC (HIGH/CRITICAL = positive class)
"""
from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass

import structlog

from orchestrator.graph import run_pipeline

log = structlog.get_logger(__name__)


@dataclass
class ConsistencyResult:
    transaction_id: str
    scores: list[int]
    mean: float
    std_dev: float
    consistent: bool  # True if std_dev < 2


@dataclass
class CalibrationResult:
    cohen_kappa: float
    accuracy: float
    confusion_matrix: dict[str, dict[str, int]]


async def evaluate_score_consistency(
    transaction: dict,
    n_runs: int = 5,
) -> ConsistencyResult:
    """
    Run the same transaction through the pipeline N times.
    Measures standard deviation of risk scores.
    Target: std_dev < 2 for consistent scoring.
    """
    scores: list[int] = []
    for i in range(n_runs):
        log.info("Consistency run", run=i + 1, total=n_runs)
        state = await run_pipeline(transaction)
        risk = state.get("risk", {})
        score = risk.get("risk_score", 0) if risk else 0
        scores.append(score)

    mean = statistics.mean(scores)
    std_dev = statistics.stdev(scores) if len(scores) > 1 else 0.0

    return ConsistencyResult(
        transaction_id=transaction.get("id", "?"),
        scores=scores,
        mean=mean,
        std_dev=std_dev,
        consistent=std_dev < 2.0,
    )


def evaluate_calibration(
    predictions: list[dict],  # [{"risk_score": int, "risk_level": str}]
    ground_truth: list[str],  # ["LOW", "HIGH", ...]
) -> CalibrationResult:
    """
    Compare predicted risk levels with human-labeled ground truth.
    Computes Cohen's Kappa and accuracy.
    """
    from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix

    labels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    predicted_levels = [p["risk_level"] for p in predictions]

    kappa = cohen_kappa_score(ground_truth, predicted_levels, labels=labels)
    accuracy = accuracy_score(ground_truth, predicted_levels)

    cm = confusion_matrix(ground_truth, predicted_levels, labels=labels)
    cm_dict = {
        actual: {predicted: int(cm[i][j]) for j, predicted in enumerate(labels)}
        for i, actual in enumerate(labels)
    }

    return CalibrationResult(
        cohen_kappa=kappa,
        accuracy=accuracy,
        confusion_matrix=cm_dict,
    )


def evaluate_discrimination(
    predictions: list[dict],  # [{"risk_score": int}]
    ground_truth: list[str],  # ["LOW", "HIGH", ...]
) -> float:
    """
    Compute AUC-ROC treating HIGH/CRITICAL as the positive class.
    Returns AUC score (0.5 = random, 1.0 = perfect).
    """
    from sklearn.metrics import roc_auc_score

    scores = [p["risk_score"] for p in predictions]
    binary_labels = [1 if gt in {"HIGH", "CRITICAL"} else 0 for gt in ground_truth]

    if sum(binary_labels) == 0 or sum(binary_labels) == len(binary_labels):
        log.warning("All samples in same class — AUC-ROC not defined")
        return 0.5

    return roc_auc_score(binary_labels, scores)


# ─── Labeled evaluation dataset ──────────────────────────────────────────────

LABELED_DATASET = [
    {
        "transaction": {
            "id": "risk-eval-001",
            "sender_name": "Acme Corp Ltd",
            "receiver_name": "Phantom Holdings BVI",
            "amount": 500_000,
            "currency": "USD",
            "description": "Consulting payment",
            "sender_account": "GB29NWBK60161331926819",
            "receiver_account": "",
            "timestamp": "2024-01-15T10:30:00",
        },
        "human_label": "HIGH",
    },
    {
        "transaction": {
            "id": "risk-eval-002",
            "sender_name": "John Doe",
            "receiver_name": "Jane Doe",
            "amount": 200,
            "currency": "GBP",
            "description": "Birthday gift",
            "sender_account": "",
            "receiver_account": "",
            "timestamp": "2024-01-16T09:00:00",
        },
        "human_label": "LOW",
    },
    {
        "transaction": {
            "id": "risk-eval-003",
            "sender_name": "Narco Capital S.A.",
            "receiver_name": "Shell Corp BVI",
            "amount": 3_000_000,
            "currency": "USD",
            "description": "Investment in Panama real estate",
            "sender_account": "",
            "receiver_account": "",
            "timestamp": "2024-01-17T14:00:00",
        },
        "human_label": "CRITICAL",
    },
    {
        "transaction": {
            "id": "risk-eval-004",
            "sender_name": "StartupCo Inc",
            "receiver_name": "AWS Marketplace",
            "amount": 8_500,
            "currency": "USD",
            "description": "Monthly cloud infrastructure bill",
            "sender_account": "",
            "receiver_account": "",
            "timestamp": "2024-01-18T11:00:00",
        },
        "human_label": "LOW",
    },
]
