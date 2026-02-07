"""
AI Data Science Employee v0.6 - Feature Engineering Module
Insight-driven feature creation and intelligent feature selection.

This module provides:
- Insight-driven feature engineering from v0.5 outputs
- Three-stage feature selection (filter, embedded, wrapper)
- Smart categorical encoding based on cardinality
"""

from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector

__version__ = "0.6.0"
__all__ = ["InsightDrivenFeatureEngineer", "ThreeStageFeatureSelector"]
