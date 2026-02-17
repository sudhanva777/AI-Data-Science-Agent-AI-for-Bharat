"""
AutoML Tool — wraps v0.7 AutoML training pipeline.
"""

import sys
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np

from ai_ds_v2.tools.base_tool import BaseTool

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class AutoMLTool(BaseTool):
    """Runs AutoML training on prepared features."""

    def __init__(self):
        super().__init__(
            name="automl",
            description="Train models using AutoML (v0.7 pipeline)",
        )

    def _run_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        import logging
        data_path = input_data.get("data_path") or input_data.get("dataset_path")
        logging.info(f"AUTOML DATASET: {data_path}")
        
        # HARD GUARD
        if not data_path:
             return {
                "success": False,
                "error": "AutoML blocked: dataset_path empty"
            }

        target_column = input_data.get("target_column", "")

        df = pd.read_csv(data_path)
        if target_column not in df.columns:
            raise ValueError(f"Target '{target_column}' not in dataset")

        y = df[target_column]
        X = df.drop(columns=[target_column]).select_dtypes(include=[np.number])

        if X.empty:
            raise ValueError("No numeric features for training")

        # Try v0.7 AutoML
        try:
            from ds_agent_v0_7.automl.model_pool import ModelPoolManager
            from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
            from ds_agent_v0_7.automl.trainer import TwoStageTrainer
            from ds_agent_v0_7.automl.problem_detector import ProblemDetector

            problem_type = ProblemDetector.detect(df, target_column)
            splitter = SmartDataSplitter()
            splits = splitter.split(X, y, problem_type)

            pool = ModelPoolManager(problem_type)
            trainer = TwoStageTrainer(pool, problem_type)
            results = trainer.stage1_baseline(splits["X_train"], splits["y_train"])

            best_name = max(results, key=lambda k: results[k].get("mean_cv_score", 0))
            best_score = results[best_name].get("mean_cv_score", 0)

            return {
                "best_model": best_name,
                "score": round(best_score, 4),
                "problem_type": problem_type,
                "n_models_evaluated": len(results),
            }

        except ImportError:
            # Fallback: simple sklearn
            from sklearn.model_selection import cross_val_score
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            X = X.fillna(X.median())
            is_classification = y.nunique() <= 20

            model = RandomForestClassifier(n_estimators=50, random_state=42) if is_classification else RandomForestRegressor(n_estimators=50, random_state=42)
            scoring = "accuracy" if is_classification else "r2"
            scores = cross_val_score(model, X, y, cv=3, scoring=scoring)

            return {
                "best_model": type(model).__name__,
                "score": round(scores.mean(), 4),
                "problem_type": "classification" if is_classification else "regression",
                "n_models_evaluated": 1,
                "fallback": True,
            }

    def get_schema(self) -> Dict[str, Any]:
        return {
            "input": {"data_path": "str", "target_column": "str"},
            "output": {"best_model": "str", "score": "float", "problem_type": "str"},
        }
