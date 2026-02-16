"""
Confidence Validator for Autonomous Data Science System

Validates input data quality before pipeline execution:
- Dataset existence and readability
- Target column presence
- Data quality checks (rows, columns, variance)
- Returns confidence score (0.0-1.0) with diagnostic info

Threshold: 0.75 — below this, execution is blocked.
"""

import os
from typing import Dict, Any, List, Tuple
from pathlib import Path

import pandas as pd


class ConfidenceValidator:
    """
    Pre-execution input validator with confidence scoring.

    Validates dataset quality and readiness before the Supervisor
    commits to running the full pipeline. Prevents wasted compute
    on obviously bad inputs.
    """

    CONFIDENCE_THRESHOLD = 0.75

    @staticmethod
    def validate(data_path: str, target_column: str) -> Dict[str, Any]:
        """
        Validate input data and return a confidence assessment.

        Args:
            data_path: Path to input CSV file
            target_column: Name of the target column

        Returns:
            {
                "confidence": float (0.0–1.0),
                "passed": bool,
                "checks": {<check_name>: {"passed": bool, "detail": str}},
                "concerns": [<list of concern strings>]
            }
        """
        checks: Dict[str, Dict[str, Any]] = {}
        concerns: List[str] = []
        score = 1.0  # Start at 100% confidence, deduct for issues

        # ── Check 1: File exists ────────────────────────────
        file_exists = os.path.exists(data_path)
        checks["file_exists"] = {
            "passed": file_exists,
            "detail": f"Path: {data_path}",
        }
        if not file_exists:
            concerns.append(f"Dataset file not found: {data_path}")
            return {
                "confidence": 0.0,
                "passed": False,
                "checks": checks,
                "concerns": concerns,
            }

        # ── Check 2: File is readable CSV ───────────────────
        try:
            df = pd.read_csv(data_path, nrows=5000)
            checks["file_readable"] = {"passed": True, "detail": "CSV parsed OK"}
        except Exception as e:
            checks["file_readable"] = {"passed": False, "detail": str(e)}
            concerns.append(f"Cannot read CSV: {e}")
            return {
                "confidence": 0.0,
                "passed": False,
                "checks": checks,
                "concerns": concerns,
            }

        # ── Check 3: Target column exists ───────────────────
        target_exists = target_column in df.columns
        checks["target_exists"] = {
            "passed": target_exists,
            "detail": f"Target '{target_column}' {'found' if target_exists else 'NOT found'} in {list(df.columns[:10])}",
        }
        if not target_exists:
            concerns.append(f"Target column '{target_column}' not in dataset")
            score -= 0.50

        # ── Check 4: Minimum rows ──────────────────────────
        n_rows = len(df)
        min_rows = 10
        has_enough_rows = n_rows >= min_rows
        checks["min_rows"] = {
            "passed": has_enough_rows,
            "detail": f"{n_rows} rows (min: {min_rows})",
        }
        if not has_enough_rows:
            concerns.append(f"Too few rows: {n_rows} < {min_rows}")
            score -= 0.30

        # ── Check 5: Minimum columns ──────────────────────
        n_cols = len(df.columns)
        min_cols = 2
        has_enough_cols = n_cols >= min_cols
        checks["min_columns"] = {
            "passed": has_enough_cols,
            "detail": f"{n_cols} columns (min: {min_cols})",
        }
        if not has_enough_cols:
            concerns.append(f"Too few columns: {n_cols} < {min_cols}")
            score -= 0.25

        # ── Check 6: Target variance ──────────────────────
        if target_exists:
            n_unique = df[target_column].nunique()
            has_variance = n_unique > 1
            checks["target_variance"] = {
                "passed": has_variance,
                "detail": f"{n_unique} unique values",
            }
            if not has_variance:
                concerns.append(f"Target has no variance ({n_unique} unique value)")
                score -= 0.30

        # ── Check 7: Missing data ratio ──────────────────
        missing_ratio = df.isna().sum().sum() / (n_rows * n_cols) if (n_rows * n_cols) > 0 else 0.0
        acceptable_missing = missing_ratio < 0.5
        checks["missing_data"] = {
            "passed": acceptable_missing,
            "detail": f"{missing_ratio:.1%} missing values",
        }
        if not acceptable_missing:
            concerns.append(f"High missing data ratio: {missing_ratio:.1%}")
            score -= 0.20
        elif missing_ratio > 0.2:
            concerns.append(f"Moderate missing data: {missing_ratio:.1%}")
            score -= 0.05

        # ── Check 8: File size sanity ─────────────────────
        file_size_mb = os.path.getsize(data_path) / (1024 * 1024)
        checks["file_size"] = {
            "passed": file_size_mb < 500,
            "detail": f"{file_size_mb:.1f} MB",
        }
        if file_size_mb >= 500:
            concerns.append(f"Very large file: {file_size_mb:.1f} MB")
            score -= 0.10

        # ── Final score ──────────────────────────────────
        confidence = max(0.0, min(1.0, score))
        passed = confidence >= ConfidenceValidator.CONFIDENCE_THRESHOLD

        return {
            "confidence": round(confidence, 4),
            "passed": passed,
            "checks": checks,
            "concerns": concerns,
        }
