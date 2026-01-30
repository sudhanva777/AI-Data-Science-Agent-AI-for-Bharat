"""
AI Data Science Employee v0.2 - Master Agent
Simple pipeline orchestrator - routes CSV to quality analysis
CRITICAL: This is NOT a chatbot, it's a pipeline controller
"""

import pandas as pd
import os
import sys
from typing import Optional

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ds_agent_v0_2.agents.quality_agent import QualityAnalyzer, get_verdict
from ds_agent_v0_2.memory.memory_manager import MemoryManager
from ds_agent_v0_2.llm.llama_client import LlamaClient
from ds_agent_v0_2.reports.comparison import DatasetComparator
from ds_agent_v0_2.reports.trends import TrendDetector
from ds_agent_v0_2.config import REPORT_CONFIG

class MasterAgent:
    """
    Pipeline orchestrator for data quality analysis
    PHILOSOPHY: Route → Execute → Report (no conversation)
    """
    
    def __init__(self, user_id: str = "ds_agent_system"):
        self.user_id = user_id
        self.memory = MemoryManager(user_id)
        self.llm = LlamaClient()
        self.comparator = None
        self.trend_detector = TrendDetector()
    
    def analyze_csv(self, csv_path: str) -> dict:
        """
        Complete analysis pipeline for a CSV file
        Returns structured analysis results
        """
        
        # Validate file
        if not os.path.exists(csv_path):
            return {'error': f'File not found: {csv_path}'}
        
        # Extract dataset name
        dataset_name = os.path.basename(csv_path)
        
        print("=" * REPORT_CONFIG['separator_width'])
        print("AI DATA SCIENCE EMPLOYEE v0.2 - DATA QUALITY REPORT")
        print("=" * REPORT_CONFIG['separator_width'])
        print(f"\n📊 Dataset: {dataset_name}")
        
        # Load data
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            print(f"   Rows: {len(df):,} | Columns: {df.shape[1]}")
        except Exception as e:
            return {'error': f'Failed to load CSV: {str(e)}'}
        
        # Run quality analysis (DETERMINISTIC)
        analyzer = QualityAnalyzer(df)
        score, issues = analyzer.run()
        verdict = get_verdict(score, issues)
        
        # Count issues by severity
        critical_count = len([i for i in issues if i['severity'] == 'CRITICAL'])
        high_count = len([i for i in issues if i['severity'] == 'HIGH'])
        medium_count = len([i for i in issues if i['severity'] == 'MEDIUM'])
        low_count = len([i for i in issues if i['severity'] == 'LOW'])
        
        # Display core results
        print(f"\n⚖️  QUALITY SCORE: {score}/100")
        print(f"   VERDICT: {verdict}")
        print(f"\n🔍 ISSUES DETECTED: {len(issues)}")
        print("\n" + "-" * REPORT_CONFIG['separator_width'])
        
        # Display issues by severity
        self._display_issues(issues)
        
        # Get historical context
        past_summaries_raw = self.memory.get_analysis_history(limit=10)
        past_summaries = [self.memory.parse_summary(s) for s in past_summaries_raw]
        past_summaries = [s for s in past_summaries if s is not None]
        
        # Run comparison (DETERMINISTIC)
        comparison_text = ""
        trends_text = ""
        
        if past_summaries:
            print("\n" + "-" * REPORT_CONFIG['separator_width'])
            print("📈 HISTORICAL COMPARISON\n")
            
            # Compare to past datasets
            comparator = DatasetComparator(score, issues)
            comparison = comparator.compare_to_history(past_summaries)
            comparison_text = comparator.generate_comparison_text(comparison)
            print(comparison_text)
            
            # Detect trends
            past_scores = self.memory.get_recent_scores(limit=10)
            if past_scores:
                past_scores.append(score)  # Include current
                trend = self.trend_detector.detect_trends(past_scores)
                trends_text = self.trend_detector.generate_trend_text(trend)
                print("\n" + trends_text)
        
        # LLM explanation (EXPLANATION ONLY)
        print("\n" + "-" * REPORT_CONFIG['separator_width'])
        print("📝 ANALYSIS:\n")
        
        past_context = None
        if past_summaries:
            past_context = f"Previous {len(past_summaries)} datasets averaged {sum(s['score'] for s in past_summaries)/len(past_summaries):.1f}/100"
        
        explanation = self.llm.explain_quality_report(
            score=score,
            verdict=verdict,
            issues=issues,
            df_shape=df.shape,
            past_context=past_context
        )
        print(explanation)
        
        # Store in memory (FACTUAL ONLY)
        self.memory.store_analysis(
            dataset_name=dataset_name,
            score=score,
            verdict=verdict,
            n_rows=len(df),
            n_cols=df.shape[1],
            critical_issues=critical_count,
            high_issues=high_count,
            total_issues=len(issues)
        )
        
        print("\n" + "=" * REPORT_CONFIG['separator_width'])
        
        # Return structured results
        return {
            'dataset_name': dataset_name,
            'score': score,
            'verdict': verdict,
            'n_rows': len(df),
            'n_cols': df.shape[1],
            'issues': issues,
            'critical_count': critical_count,
            'high_count': high_count,
            'medium_count': medium_count,
            'low_count': low_count,
            'comparison': comparison_text,
            'trends': trends_text,
            'explanation': explanation
        }
    
    def _display_issues(self, issues: list):
        """Display issues grouped by severity"""
        
        for severity in ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']:
            sev_issues = [i for i in issues if i['severity'] == severity]
            if sev_issues:
                print(f"\n{severity} ({len(sev_issues)}):")
                for issue in sev_issues:
                    print(f"  • {issue['column']}: {issue['metric']}")
                    print(f"    → {issue['suggested_action']}")
    
    def batch_analyze(self, csv_paths: list) -> list:
        """
        Analyze multiple CSV files sequentially
        Returns list of analysis results
        """
        
        results = []
        for csv_path in csv_paths:
            result = self.analyze_csv(csv_path)
            results.append(result)
            print("\n\n")
        
        return results