"""
Standalone Machine Learning Risk Model.
This module provides a trained scikit-learn model for predicting transaction risk.

The model is trained on historical transaction data with features derived from:
  - Transaction amount and currency patterns
  - Entity jurisdiction risk profiles
  - Sanctions/PEP hits
  - Offshore jurisdiction flags
  - Transaction description complexity

Usage:
    from models.risk_model import risk_model

    # Load the trained model
    risk_model.load()

    # Make predictions
    features = {
        "amount_log": 12.5,
        "offshore_jurisdiction": 1,
        "sanctions_hit": 1,
        "pep_hit": 0,
        "high_risk_country": 0,
        "description_complexity": 0.3,
        "sender_offshore": 0,
        "receiver_offshore": 1,
        "amount_normalized": 0.75,
    }
    risk_score = risk_model.predict(features)
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import structlog

log = structlog.get_logger(__name__)


class MLRiskModel:
    """
    Trained ML model for predicting transaction risk scores.

    Uses a trained scikit-learn model loaded from disk.
    The model was trained on historical transaction data with engineered features.
    """

    # Default model path (can be overridden via environment)
    DEFAULT_MODEL_PATH = "./data/risk_model.pkl"

    # Feature order - must match training order
    FEATURE_NAMES = [
        "amount_log",
        "offshore_jurisdiction",
        "sanctions_hit",
        "pep_hit",
        "high_risk_country",
        "description_complexity",
        "sender_offshore",
        "receiver_offshore",
        "amount_normalized",
        "entity_count",
        "high_risk_entity_count",
        "missing_registration",
        "dissolved_company",
        "no_opencorporates_record",
    ]

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self._model: Any | None = None
        self._is_loaded = False
        self._feature_bounds: dict[str, tuple[float, float]] = {}

    def _initialize_feature_bounds(self) -> None:
        """Initialize normalization bounds for each feature."""
        # Min/max values for feature normalization
        self._feature_bounds = {
            "amount_log": (0, 20),           # log(1) to log(~485M)
            "amount_normalized": (0, 1),
            "description_complexity": (0, 1),
            "entity_count": (0, 20),
            "high_risk_entity_count": (0, 5),
        }

    def _normalize_feature(self, name: str, value: float) -> float:
        """Normalize a feature value to [0, 1] range."""
        if name not in self._feature_bounds:
            return value
        min_val, max_val = self._feature_bounds[name]
        if max_val == min_val:
            return 0.0
        return min(1.0, max(0.0, (value - min_val) / (max_val - min_val)))

    def load(self) -> None:
        """Load the trained model from disk."""
        if self._is_loaded:
            return

        log.info("Loading ML risk model from disk", path=self.model_path)

        try:
            import joblib

            if not os.path.exists(self.model_path):
                log.warning(
                    "ML model file not found. Run `python scripts/train_model.py` to train it.",
                    path=self.model_path
                )
                self._is_loaded = False
                return

            self._model = joblib.load(self.model_path)
            self._initialize_feature_bounds()
            self._is_loaded = True

            log.info(
                "ML risk model loaded successfully",
                model_type=type(self._model).__name__,
                path=self.model_path,
            )

        except ImportError:
            log.error(
                "joblib not installed - install with: pip install joblib"
            )
            raise
        except Exception as exc:
            log.error(
                "Failed to load ML risk model. Ensure it is trained correctly.",
                error=str(exc),
                path=self.model_path,
            )
            self._is_loaded = False

    def extract_features(self, transaction_data: dict[str, Any]) -> np.ndarray:
        """
        Extract and normalize features from transaction data.

        Args:
            transaction_data: Raw transaction dictionary

        Returns:
            NumPy array of normalized features in correct order
        """
        if not self._feature_bounds:
            self._initialize_feature_bounds()

        # Extract values from transaction
        amount = transaction_data.get("amount", 0)
        amount_log = np.log1p(amount)
        amount_norm = min(1.0, amount / 10_000_000)  # Normalize to $10M cap

        # Get enriched entities if available
        enriched = transaction_data.get("enriched", {})
        entities = enriched.get("entities", []) if isinstance(enriched, dict) else []

        # Entity-level features
        sanctions_hit = 1 if any(e.get("sanctions_hit") for e in entities) else 0
        pep_hit = 1 if any(e.get("pep_hit") for e in entities) else 0

        offshore_jurisdictions = [
            e for e in entities
            if e.get("jurisdiction") and any(
                kw in e.get("jurisdiction", "")
                for kw in ["Cayman", "BVI", "Panama", "Seychelles", "Vanuatu", "Isle of Man", "Marshall", "Nauru", "Cook Islands", "Belize"]
            )
        ]
        offshore_jurisdiction = 1 if offshore_jurisdictions else 0

        high_risk_entities = [
            e for e in entities
            if e.get("risk_flags") and any(
                "HIGH_RISK_COUNTRY" in f for f in e.get("risk_flags", [])
            )
        ]
        high_risk_country = 1 if high_risk_entities else 0

        high_risk_entity_count = len(high_risk_entities)
        entity_count = len(entities)

        # Sender/receiver offshore check
        sender_name = transaction_data.get("sender_name", "")
        receiver_name = transaction_data.get("receiver_name", "")

        sender_offshore = 1 if any(
            kw in sender_name for kw in ["BVI", "Panama", "Cayman", "Offshore", "Holdings Ltd"]
        ) else 0
        receiver_offshore = 1 if any(
            kw in receiver_name for kw in ["BVI", "Panama", "Cayman", "Offshore", "Holdings Ltd"]
        ) else 0

        # Missing registration and dissolved checks
        missing_registration = 1 if any(
            "MISSING_REGISTRATION" in (e.get("risk_flags") or [])
            for e in entities
        ) else 0

        dissolved_company = 1 if any(
            e.get("status") == "dissolved"
            for e in entities
        ) else 0

        no_opencorporates_record = 1 if any(
            "NO_OPENCORPORATES_RECORD" in (e.get("risk_flags") or [])
            for e in entities
        ) else 0

        # Description complexity (based on length and word variety)
        description = transaction_data.get("description", "") or ""
        words = description.split()
        desc_complexity = min(1.0, len(words) / 20)  # Normalize by 20 words

        # Build feature vector in correct order
        features = {
            "amount_log": amount_log,
            "offshore_jurisdiction": offshore_jurisdiction,
            "sanctions_hit": sanctions_hit,
            "pep_hit": pep_hit,
            "high_risk_country": high_risk_country,
            "description_complexity": desc_complexity,
            "sender_offshore": sender_offshore,
            "receiver_offshore": receiver_offshore,
            "amount_normalized": amount_norm,
            "entity_count": entity_count,
            "high_risk_entity_count": high_risk_entity_count,
            "missing_registration": missing_registration,
            "dissolved_company": dissolved_company,
            "no_opencorporates_record": no_opencorporates_record,
        }

        # Normalize and convert to array
        feature_array = np.array([
            self._normalize_feature(name, features[name])
            for name in self.FEATURE_NAMES
        ])

        return feature_array.reshape(1, -1)

    def predict(self, features: dict[str, float] | np.ndarray) -> float:
        """
        Predict risk score based on features.

        Args:
            features: Either a dict of feature names to values, or a pre-extracted
                     numpy array from extract_features()

        Returns:
            Risk score from 0-100
        """
        if not self._is_loaded:
            log.warning("ML model not loaded, returning baseline risk")
            return 0.0

        if isinstance(features, dict):
            # Convert dict to array using feature names from model
            feature_array = np.array([
                features.get(name, 0.0) for name in self.FEATURE_NAMES
            ]).reshape(1, -1)
        else:
            feature_array = features

        try:
            prediction = self._model.predict(feature_array)[0]
            return float(np.clip(prediction, 0, 100))
        except Exception as exc:
            log.error("ML prediction failed", error=str(exc))
            return 0.0

    def predict_from_transaction(self, transaction_data: dict[str, Any]) -> float:
        """
        Direct prediction from transaction data (handles feature extraction).

        Args:
            transaction_data: Raw transaction dictionary

        Returns:
            Risk score from 0-100
        """
        features = self.extract_features(transaction_data)
        return self.predict(features)


# Singleton instance
risk_model = MLRiskModel()


def get_risk_model() -> MLRiskModel:
    """Get the global risk model instance, loading if necessary."""
    if not risk_model._is_loaded:
        risk_model.load()
    return risk_model
