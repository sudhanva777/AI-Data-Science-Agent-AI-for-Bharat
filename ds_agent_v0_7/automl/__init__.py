"""
AutoML submodule for v0.7
"""

from ds_agent_v0_7.automl.problem_detector import ProblemDetector
from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
from ds_agent_v0_7.automl.meta_learner import MetaLearner
from ds_agent_v0_7.automl.model_pool import ModelPoolManager
from ds_agent_v0_7.automl.trainer import TwoStageTrainer
from ds_agent_v0_7.automl.evaluator import ModelEvaluator, VotingEnsemble
from ds_agent_v0_7.automl.explainability import ExplainabilityEngine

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
