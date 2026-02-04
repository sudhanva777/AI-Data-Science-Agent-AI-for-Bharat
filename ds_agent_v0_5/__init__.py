# v0.5 Insights & Recommendation Agent
"""
AI Data Science Employee v0.5 - Insights & Recommendation Agent
Hybrid rule-based + LLM-powered insight generation.
"""

from .agent_core import (
    InsightsAgentV5,
    InsightsReport,
    Insight,
    Recommendation,
    ProcessingMode,
    Severity,
    run_v05_analysis
)

__version__ = "0.5.0"
__all__ = [
    "InsightsAgentV5",
    "InsightsReport", 
    "Insight",
    "Recommendation",
    "ProcessingMode",
    "Severity",
    "run_v05_analysis"
]
