"""
Insight Prioritizer - Ranks and filters insights by importance
"""
from typing import Dict, Any, List
from ..core.base_agent import BaseAgent
from ..config.eda_config import AnalysisResult


class InsightPrioritizer(BaseAgent):
    """
    Prioritizes insights based on:
    - Business relevance
    - Statistical significance
    - Actionability
    - Novelty
    """
    
    def __init__(self):
        super().__init__(name="InsightPrioritizer")
    
    def execute(self, data: Dict[str, Any], context: Dict[str, Any] = None) -> AnalysisResult:
        """
        Prioritize and rank insights
        
        Args:
            data: Dictionary with 'insights' key containing list of insights
            context: Analysis context
            
        Returns:
            AnalysisResult with prioritized insights
        """
        self.log_info("Prioritizing insights...")
        
        insights = data.get("insights", [])
        context_info = data.get("context", {})
        
        # Score each insight
        scored_insights = []
        for insight in insights:
            score = self._calculate_priority_score(insight, context_info)
            scored_insights.append({
                **insight,
                "priority_score": score
            })
        
        # Sort by score
        scored_insights.sort(key=lambda x: x["priority_score"], reverse=True)
        
        # Assign priority tiers
        n_insights = len(scored_insights)
        for i, insight in enumerate(scored_insights):
            if i < n_insights * 0.2:
                insight["priority_tier"] = "critical"
            elif i < n_insights * 0.5:
                insight["priority_tier"] = "high"
            elif i < n_insights * 0.8:
                insight["priority_tier"] = "medium"
            else:
                insight["priority_tier"] = "low"
        
        self.log_info(f"Prioritized {len(scored_insights)} insights")
        
        return AnalysisResult(
            analyzer_name="InsightPrioritizer",
            analysis_type="prioritization",
            results={"prioritized_insights": scored_insights},
            insights=[],
            metadata={"n_insights": len(scored_insights)}
        )
    
    def _calculate_priority_score(self, insight: Dict, context: Dict) -> float:
        """Calculate priority score for an insight"""
        score = 0.0
        
        # Base score from explicit priority
        priority_map = {"critical": 10, "high": 7, "medium": 4, "low": 2}
        score += priority_map.get(insight.get("priority", "medium"), 4)
        
        # Target-related insights get higher priority
        target_col = context.get("target_info", {}).get("target_column")
        if target_col and target_col in insight.get("feature", ""):
            score += 5
        
        # Type-based scoring
        type_scores = {
            "target_relationship": 8,
            "correlation": 6,
            "temporal": 7,
            "clustering": 5,
            "univariate_numeric": 3,
            "univariate_categorical": 3
        }
        score += type_scores.get(insight.get("type", ""), 0)
        
        return score
