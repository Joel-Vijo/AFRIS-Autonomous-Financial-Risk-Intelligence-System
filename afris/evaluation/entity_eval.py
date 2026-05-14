"""
Evaluation Framework — Entity Extraction Accuracy
──────────────────────────────────────────────────
Computes token-level Precision, Recall, F1 for entity extraction
against a labeled ground truth dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import structlog

log = structlog.get_logger(__name__)

EntityType = Literal["persons", "companies", "countries", "ibans", "currencies"]


@dataclass
class ExtractionEvalResult:
    entity_type: str
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int

    def __str__(self) -> str:
        return (
            f"{self.entity_type:15s} | P={self.precision:.3f} | "
            f"R={self.recall:.3f} | F1={self.f1:.3f} | "
            f"TP={self.tp} FP={self.fp} FN={self.fn}"
        )


@dataclass
class EvalSample:
    transaction_id: str
    prediction: dict[str, list[str]]   # EntityBundle as dict
    ground_truth: dict[str, list[str]] # Labeled ground truth


def _normalize_set(items: list[str]) -> set[str]:
    """Normalize entity strings for comparison (lowercase, strip)."""
    return {item.strip().lower() for item in items if item.strip()}


def evaluate_entity_extraction(
    samples: list[EvalSample],
    entity_types: list[str] | None = None,
) -> dict[str, ExtractionEvalResult]:
    """
    Compute Precision, Recall, F1 per entity type across all samples.

    Args:
        samples: List of EvalSample with predictions and ground truth.
        entity_types: Which entity types to evaluate. Default: all.

    Returns:
        Dict mapping entity_type → ExtractionEvalResult
    """
    if entity_types is None:
        entity_types = ["persons", "companies", "countries", "ibans", "currencies"]

    results: dict[str, ExtractionEvalResult] = {}

    for etype in entity_types:
        tp = fp = fn = 0

        for sample in samples:
            predicted = _normalize_set(sample.prediction.get(etype, []))
            truth = _normalize_set(sample.ground_truth.get(etype, []))

            tp += len(predicted & truth)
            fp += len(predicted - truth)
            fn += len(truth - predicted)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        results[etype] = ExtractionEvalResult(
            entity_type=etype,
            precision=precision,
            recall=recall,
            f1=f1,
            tp=tp,
            fp=fp,
            fn=fn,
        )

    return results


def print_eval_report(results: dict[str, ExtractionEvalResult]) -> None:
    print("\n" + "=" * 70)
    print("ENTITY EXTRACTION EVALUATION REPORT")
    print("=" * 70)
    print(f"{'Entity Type':15s} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | Counts")
    print("-" * 70)
    f1_scores = []
    for etype, res in results.items():
        print(res)
        f1_scores.append(res.f1)
    print("-" * 70)
    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    print(f"{'Macro F1':15s}                                  {macro_f1:.3f}")
    print("=" * 70 + "\n")


# ─── Sample ground truth dataset ─────────────────────────────────────────────

SAMPLE_EVAL_DATASET: list[dict] = [
    {
        "transaction": {
            "id": "eval-001",
            "sender_name": "Acme Corp Ltd",
            "receiver_name": "Phantom Holdings BVI",
            "amount": 500000,
            "currency": "USD",
            "description": "Payment for consulting services to John Smith in Cayman Islands",
            "sender_account": "GB29NWBK60161331926819",
            "receiver_account": "KY12CAYM00000001234567",
            "timestamp": "2024-01-15T10:30:00",
        },
        "ground_truth": {
            "persons": ["John Smith"],
            "companies": ["Acme Corp Ltd", "Phantom Holdings BVI"],
            "countries": ["Cayman Islands"],
            "ibans": ["GB29NWBK60161331926819", "KY12CAYM00000001234567"],
            "currencies": ["USD"],
        },
    },
    {
        "transaction": {
            "id": "eval-002",
            "sender_name": "Deutsche Bank AG",
            "receiver_name": "Narco Capital S.A.",
            "amount": 2500000,
            "currency": "EUR",
            "description": "Wire transfer for Panama real estate investment — ref Maria Garcia",
            "sender_account": "DE89370400440532013000",
            "receiver_account": "",
            "timestamp": "2024-02-20T14:00:00",
        },
        "ground_truth": {
            "persons": ["Maria Garcia"],
            "companies": ["Deutsche Bank AG", "Narco Capital S.A."],
            "countries": ["Panama"],
            "ibans": ["DE89370400440532013000"],
            "currencies": ["EUR"],
        },
    },
    {
        "transaction": {
            "id": "eval-003",
            "sender_name": "Tech Startup Inc",
            "receiver_name": "Cloud Services LLC",
            "amount": 12500,
            "currency": "USD",
            "description": "Monthly SaaS subscription payment Q1 2024",
            "sender_account": "US64SVBK00000000012345",
            "receiver_account": "US64SVBK00000000098765",
            "timestamp": "2024-03-01T09:00:00",
        },
        "ground_truth": {
            "persons": [],
            "companies": ["Tech Startup Inc", "Cloud Services LLC"],
            "countries": [],
            "ibans": ["US64SVBK00000000012345", "US64SVBK00000000098765"],
            "currencies": ["USD"],
        },
    },
]
