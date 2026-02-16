"""
Confidence Validator — validates intent confidence and generates clarifications.

Features:
- Confidence threshold enforcement (0.75)
- Clarification question generation for low-confidence intents
- Dataset-level quality validation
"""

import os
from typing import Dict, Any, List

import pandas as pd

from ai_ds_v2.schemas.task_intent import TaskIntent
from ai_ds_v2.schemas.clarification_request import ClarificationRequest


class ConfidenceValidator:
    """
    Validates intent confidence scores and dataset quality.

    Two validation modes:
    1. Intent confidence — is the parsed intent trustworthy?
    2. Dataset confidence — is the dataset suitable for the task?
    """

    INTENT_THRESHOLD = 0.75
    DATASET_THRESHOLD = 0.75

    # ── Intent Confidence ─────────────────────────────────────
    def validate_intent(self, intent: TaskIntent) -> bool:
        """Check if intent confidence meets threshold."""
        return intent.confidence >= self.INTENT_THRESHOLD

    def generate_clarification(
        self, intent: TaskIntent, user_input: str
    ) -> ClarificationRequest:
        """Generate clarification questions for low-confidence intents."""
        questions: List[str] = []

        if intent.confidence < 0.5:
            questions.append("What would you like to accomplish with this data?")
            questions.append("Is this a classification or regression task?")
        elif intent.confidence < self.INTENT_THRESHOLD:
            if intent.dataset_path:
                questions.append(
                    f"Did you mean to use '{intent.dataset_path}' as the dataset?"
                )
            else:
                questions.append("Which dataset should I use?")
            if intent.target_column:
                questions.append(
                    f"Should I predict '{intent.target_column}'?"
                )
            else:
                questions.append("What is the target column to predict?")

        return ClarificationRequest(
            original_input=user_input,
            confidence=intent.confidence,
            questions=questions,
            suggested_intent=intent,
        )

    # ── Dataset Confidence ────────────────────────────────────
    def validate_dataset(
        self, data_path: str, target_column: str
    ) -> Dict[str, Any]:
        """
        Validate dataset quality and return confidence assessment.

        Returns:
            {"confidence": float, "passed": bool, "checks": {...}, "concerns": [...]}
        """
        checks: Dict[str, Dict] = {}
        concerns: List[str] = []
        score = 1.0

        # Check 1: File exists
        if not os.path.exists(data_path):
            return {
                "confidence": 0.0,
                "passed": False,
                "checks": {"file_exists": {"passed": False}},
                "concerns": [f"File not found: {data_path}"],
            }
        checks["file_exists"] = {"passed": True}

        # Check 2: Readable CSV
        try:
            df = pd.read_csv(data_path, nrows=5000)
            checks["file_readable"] = {"passed": True}
        except Exception as e:
            return {
                "confidence": 0.0,
                "passed": False,
                "checks": {**checks, "file_readable": {"passed": False, "detail": str(e)}},
                "concerns": [f"Cannot read CSV: {e}"],
            }

        # Check 3: Target column
        target_exists = target_column in df.columns
        checks["target_exists"] = {"passed": target_exists}
        if not target_exists:
            concerns.append(f"Target '{target_column}' not in dataset")
            score -= 0.50

        # Check 4: Min rows
        n_rows = len(df)
        has_rows = n_rows >= 10
        checks["min_rows"] = {"passed": has_rows, "detail": f"{n_rows} rows"}
        if not has_rows:
            concerns.append(f"Too few rows: {n_rows}")
            score -= 0.30

        # Check 5: Min columns
        n_cols = len(df.columns)
        has_cols = n_cols >= 2
        checks["min_columns"] = {"passed": has_cols, "detail": f"{n_cols} cols"}
        if not has_cols:
            concerns.append(f"Too few columns: {n_cols}")
            score -= 0.25

        # Check 6: Target variance
        if target_exists:
            n_unique = df[target_column].nunique()
            checks["target_variance"] = {"passed": n_unique > 1}
            if n_unique <= 1:
                concerns.append(f"No target variance ({n_unique} unique)")
                score -= 0.30

        # Check 7: Missing data
        missing_ratio = df.isna().sum().sum() / max(n_rows * n_cols, 1)
        checks["missing_data"] = {
            "passed": missing_ratio < 0.5,
            "detail": f"{missing_ratio:.1%}",
        }
        if missing_ratio >= 0.5:
            concerns.append(f"Very high missing: {missing_ratio:.1%}")
            score -= 0.20

        confidence = max(0.0, min(1.0, score))
        return {
            "confidence": round(confidence, 4),
            "passed": confidence >= self.DATASET_THRESHOLD,
            "checks": checks,
            "concerns": concerns,
        }
