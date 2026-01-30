"""
AI Data Science Employee v0.2 - Dataset Comparison
Deterministic comparison of current dataset against historical data
CRITICAL: All comparisons are computed, never inferred
"""

from typing import List, Dict, Optional
from ds_agent_v0_2.config import COMPARISON_THRESHOLDS

class DatasetComparator:
    """
    Compare current dataset quality against past analyses
    PHILOSOPHY: Compute differences, never guess
    """
    
    def __init__(self, current_score: float, current_issues: List[Dict]):
        self.current_score = current_score
        self.current_issues = current_issues
    
    def compare_to_history(self, past_summaries: List[Dict]) -> Dict:
        """
        Compare current dataset to past analyses
        Returns structured comparison results
        """
        
        if not past_summaries:
            return {
                'has_history': False,
                'message': 'No historical data for comparison'
            }
        
        # Extract scores from history
        past_scores = [s['score'] for s in past_summaries if 'score' in s]
        
        if not past_scores:
            return {
                'has_history': False,
                'message': 'Insufficient historical data'
            }
        
        # Compute statistics
        avg_past_score = sum(past_scores) / len(past_scores)
        min_past_score = min(past_scores)
        max_past_score = max(past_scores)
        
        score_delta = self.current_score - avg_past_score
        
        # Determine significance
        is_significant = abs(score_delta) >= COMPARISON_THRESHOLDS['significant_score_change']
        
        # Compare issue counts
        current_critical = len([i for i in self.current_issues if i['severity'] == 'CRITICAL'])
        current_high = len([i for i in self.current_issues if i['severity'] == 'HIGH'])
        
        avg_critical = sum(s.get('critical_issues', 0) for s in past_summaries) / len(past_summaries)
        avg_high = sum(s.get('high_issues', 0) for s in past_summaries) / len(past_summaries)
        
        critical_delta = current_critical - avg_critical
        high_delta = current_high - avg_high
        
        # Build comparison result
        comparison = {
            'has_history': True,
            'datasets_compared': len(past_summaries),
            'current_score': self.current_score,
            'avg_past_score': round(avg_past_score, 1),
            'score_delta': round(score_delta, 1),
            'is_significant_change': is_significant,
            'score_range': {
                'min': round(min_past_score, 1),
                'max': round(max_past_score, 1)
            },
            'current_critical_issues': current_critical,
            'avg_past_critical': round(avg_critical, 1),
            'critical_delta': round(critical_delta, 1),
            'current_high_issues': current_high,
            'avg_past_high': round(avg_high, 1),
            'high_delta': round(high_delta, 1)
        }
        
        return comparison
    
    def generate_comparison_text(self, comparison: Dict) -> str:
        """
        Convert comparison results to human-readable text
        Pure formatting, no inference
        """
        
        if not comparison['has_history']:
            return comparison['message']
        
        text = f"Compared to {comparison['datasets_compared']} past datasets:\n\n"
        
        # Score comparison
        delta = comparison['score_delta']
        if delta > 0:
            text += f"✓ Quality IMPROVED by {abs(delta):.1f} points "
        elif delta < 0:
            text += f"✗ Quality DEGRADED by {abs(delta):.1f} points "
        else:
            text += f"→ Quality UNCHANGED "
        
        text += f"(avg: {comparison['avg_past_score']:.1f} → current: {comparison['current_score']:.1f})\n"
        
        if comparison['is_significant_change']:
            text += "  ⚠ This is a SIGNIFICANT change\n"
        
        # Issue comparison
        crit_delta = comparison['critical_delta']
        if crit_delta != 0:
            direction = "increased" if crit_delta > 0 else "decreased"
            text += f"\nCritical issues {direction} by {abs(crit_delta):.1f} "
            text += f"(avg: {comparison['avg_past_critical']:.1f} → current: {comparison['current_critical_issues']})\n"
        
        high_delta = comparison['high_delta']
        if high_delta != 0:
            direction = "increased" if high_delta > 0 else "decreased"
            text += f"High-severity issues {direction} by {abs(high_delta):.1f} "
            text += f"(avg: {comparison['avg_past_high']:.1f} → current: {comparison['current_high_issues']})\n"
        
        return text
    
    def detect_recurring_issues(self, past_summaries: List[Dict]) -> List[str]:
        """
        Identify issues that appear repeatedly across datasets
        Rule-based detection only
        """
        
        # Count issue types across current analysis
        current_issue_types = {}
        for issue in self.current_issues:
            itype = issue['issue_type']
            column = issue.get('column', 'DATASET')
            key = f"{itype}:{column}"
            current_issue_types[key] = current_issue_types.get(key, 0) + 1
        
        # For now, flag current issues that appear severe
        # (Future: track issue patterns across multiple datasets in memory)
        recurring = []
        
        for key, count in current_issue_types.items():
            itype, column = key.split(':', 1)
            if count >= 1 and itype in {'MISSING_HIGH', 'MIXED_TYPES', 'HIGH_CARDINALITY'}:
                recurring.append(f"{itype} in '{column}'")
        
        return recurring