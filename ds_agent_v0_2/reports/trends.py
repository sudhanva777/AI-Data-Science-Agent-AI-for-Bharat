"""
AI Data Science Employee v0.2 - Trend Detection
Rule-based detection of data quality trends
CRITICAL: All trends are computed from historical scores, never guessed
"""

from typing import List, Dict
from ds_agent_v0_2.config import COMPARISON_THRESHOLDS

class TrendDetector:
    """
    Detect quality trends across multiple dataset analyses
    PHILOSOPHY: Rule-based detection, LLM only verbalizes
    """
    
    def __init__(self):
        self.window = COMPARISON_THRESHOLDS['trend_window']
        self.degradation_threshold = COMPARISON_THRESHOLDS['degradation_threshold']
        self.improvement_threshold = COMPARISON_THRESHOLDS['improvement_threshold']
    
    def detect_trends(self, scores: List[float]) -> Dict:
        """
        Detect trends from historical quality scores
        Returns structured trend data
        """
        
        if len(scores) < 2:
            return {
                'has_trend': False,
                'message': 'Insufficient data for trend analysis (need 2+ datasets)'
            }
        
        # Use recent window
        recent_scores = scores[-self.window:] if len(scores) > self.window else scores
        
        # Compute trend direction
        if len(recent_scores) >= 2:
            score_delta = recent_scores[-1] - recent_scores[0]
            avg_change = score_delta / len(recent_scores)
        else:
            score_delta = 0
            avg_change = 0
        
        # Classify trend
        trend_type = self._classify_trend(score_delta)
        
        # Detect volatility
        is_volatile = self._is_volatile(recent_scores)
        
        # Compute statistics
        avg_score = sum(recent_scores) / len(recent_scores)
        min_score = min(recent_scores)
        max_score = max(recent_scores)
        score_range = max_score - min_score
        
        trend = {
            'has_trend': True,
            'trend_type': trend_type,
            'score_delta': round(score_delta, 1),
            'avg_change_per_dataset': round(avg_change, 1),
            'is_volatile': is_volatile,
            'datasets_analyzed': len(recent_scores),
            'avg_score': round(avg_score, 1),
            'score_range': round(score_range, 1),
            'min_score': round(min_score, 1),
            'max_score': round(max_score, 1)
        }
        
        return trend
    
    def _classify_trend(self, score_delta: float) -> str:
        """Classify trend based on score change"""
        
        if score_delta <= self.degradation_threshold:
            return "DEGRADING"
        elif score_delta >= self.improvement_threshold:
            return "IMPROVING"
        elif abs(score_delta) < 5:
            return "STABLE"
        else:
            return "FLUCTUATING"
    
    def _is_volatile(self, scores: List[float]) -> bool:
        """
        Detect if quality scores are volatile
        Volatility = large swings between consecutive analyses
        """
        
        if len(scores) < 3:
            return False
        
        # Calculate consecutive differences
        diffs = [abs(scores[i] - scores[i-1]) for i in range(1, len(scores))]
        
        # Check if any swing > 20 points
        return any(d > 20 for d in diffs)
    
    def generate_trend_text(self, trend: Dict) -> str:
        """
        Convert trend data to human-readable text
        Pure formatting, no inference
        """
        
        if not trend['has_trend']:
            return trend['message']
        
        text = f"Trend Analysis ({trend['datasets_analyzed']} recent datasets):\n\n"
        
        # Main trend
        trend_type = trend['trend_type']
        delta = trend['score_delta']
        
        if trend_type == "DEGRADING":
            text += f"⚠ Quality is DEGRADING ({delta:+.1f} points over period)\n"
        elif trend_type == "IMPROVING":
            text += f"✓ Quality is IMPROVING ({delta:+.1f} points over period)\n"
        elif trend_type == "STABLE":
            text += f"→ Quality is STABLE ({delta:+.1f} points change)\n"
        else:
            text += f"~ Quality is FLUCTUATING ({delta:+.1f} points net change)\n"
        
        # Volatility warning
        if trend['is_volatile']:
            text += "⚠ HIGH VOLATILITY detected - large swings between datasets\n"
        
        # Score statistics
        text += f"\nScore range: {trend['min_score']:.1f} - {trend['max_score']:.1f} "
        text += f"(avg: {trend['avg_score']:.1f})\n"
        
        # Recommendations based on trend
        if trend_type == "DEGRADING":
            text += "\n→ ACTION: Investigate data pipeline for quality degradation\n"
        elif trend['is_volatile']:
            text += "\n→ ACTION: Stabilize data collection process\n"
        
        return text
    
    def detect_pattern_issues(self, all_issues_history: List[List[Dict]]) -> List[str]:
        """
        Detect recurring issue patterns across multiple analyses
        Future enhancement: track specific issue types
        """
        
        # Placeholder for pattern detection
        # Would require storing issue history in memory
        patterns = []
        
        return patterns
