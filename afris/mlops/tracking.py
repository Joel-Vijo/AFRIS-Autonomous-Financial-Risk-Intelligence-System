"""
MLflow experiment tracking for AFRIS.
Logs each pipeline run as an MLflow run with:
  - Parameters: transaction metadata, config
  - Metrics: risk score, feature scores, timing
  - Artifacts: full report JSON, entity bundle
"""
from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from typing import Any

import structlog

from core.config import settings

log = structlog.get_logger(__name__)


class AFRISTracker:
    """Wraps MLflow tracking for the AFRIS pipeline."""

    def __init__(self):
        try:
            import mlflow
            self._mlflow = mlflow
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(settings.mlflow_experiment_name)
            self._enabled = True
            log.info(
                "MLflow tracking enabled",
                uri=settings.mlflow_tracking_uri,
                experiment=settings.mlflow_experiment_name,
            )
        except ImportError:
            log.warning("MLflow not installed — tracking disabled")
            self._enabled = False

    @contextmanager
    def start_run(self, transaction_id: str, run_name: str | None = None):
        """Context manager that wraps a pipeline execution as an MLflow run."""
        if not self._enabled:
            yield None
            return

        with self._mlflow.start_run(run_name=run_name or f"tx-{transaction_id[:8]}") as run:
            self._mlflow.set_tags({
                "transaction_id": transaction_id,
                "system": "AFRIS",
                "version": settings.app_version,
            })
            yield run

    def log_pipeline_result(self, final_state: dict[str, Any]) -> None:
        """Log metrics and artifacts from a completed pipeline run."""
        if not self._enabled:
            return

        try:
            tx = final_state.get("transaction", {})
            risk = final_state.get("risk", {})
            report = final_state.get("report", {})
            enriched = final_state.get("enriched", {})

            # Parameters
            self._mlflow.log_params({
                "transaction_id": tx.get("id", "?"),
                "amount": tx.get("amount", 0),
                "currency": tx.get("currency", "?"),
                "llm_provider": settings.llm_provider,
                "llm_model": getattr(settings, f"{settings.llm_provider}_model", settings.openai_model),
            })

            # Metrics
            if risk:
                self._mlflow.log_metrics({
                    "risk_score": risk.get("risk_score", 0),
                    "rule_based_score": risk.get("rule_based_score", 0),
                    "llm_adjustment": risk.get("llm_adjustment", 0),
                    "entity_count": len(enriched.get("entities", [])) if enriched else 0,
                    "sanctions_hits": sum(
                        1 for e in enriched.get("entities", []) if e.get("sanctions_hit")
                    ) if enriched else 0,
                    "pipeline_errors": len(final_state.get("errors", [])),
                })

                # Per-feature scores
                for feature in risk.get("features", []):
                    safe_name = feature["name"].replace("-", "_")
                    self._mlflow.log_metric(
                        f"feature_{safe_name}", feature.get("score_contribution", 0)
                    )

            # Artifacts — dump full state as JSON
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as f:
                json.dump(final_state, f, indent=2, default=str)
                f.flush()
                self._mlflow.log_artifact(f.name, artifact_path="pipeline_output")

            log.info("MLflow run logged", transaction_id=tx.get("id"))

        except Exception as exc:
            log.warning("MLflow logging failed (non-fatal)", error=str(exc))


# Singleton
tracker = AFRISTracker()
