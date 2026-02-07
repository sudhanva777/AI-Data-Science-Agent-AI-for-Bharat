"""
AI Data Science Employee v0.7 - AutoML Core Module

This module provides:
- Problem type detection (classification, regression, time-series)
- Smart data splitting (stratified, temporal)
- Meta-learning for warm-start recommendations
- Curated model pools with Kaggle-winning algorithms
- Two-stage training (baseline + Optuna tuning)
- Model evaluation and ensembling
- Explainability with SHAP and feature importance
"""

from ds_agent_v0_7.automl.problem_detector import ProblemDetector
from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
from ds_agent_v0_7.automl.meta_learner import MetaLearner
from ds_agent_v0_7.automl.model_pool import ModelPoolManager
from ds_agent_v0_7.automl.trainer import TwoStageTrainer
from ds_agent_v0_7.automl.evaluator import ModelEvaluator, VotingEnsemble
from ds_agent_v0_7.automl.explainability import ExplainabilityEngine

__version__ = "0.7.0"
__all__ = [
    "ProblemDetector",
    "SmartDataSplitter", 
    "MetaLearner",
    "ModelPoolManager",
    "TwoStageTrainer",
    "ModelEvaluator",
    "VotingEnsemble",
    "ExplainabilityEngine"
]
