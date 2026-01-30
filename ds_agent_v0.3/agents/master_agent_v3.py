"""
AI Data Science Employee - Master Agent with v0.3 Integration
Complete pipeline: Quality Check → Auto Clean → Re-analyze
"""

import pandas as pd
import os
import sys
from typing import Optional

# Add project root to path for cross-version imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import from v0.2 (cross-version dependencies)
from ds_agent_v0_2.agents.quality_agent import QualityAnalyzer, get_verdict
from ds_agent_v0_2.memory.memory_manager import MemoryManager
from ds_agent_v0_2.llm.llama_client import LlamaClient
from ds_agent_v0_2.reports.comparison import DatasetComparator
from ds_agent_v0_2.reports.trends import TrendDetector

# Import from v0_3 (internal modules - relative imports work within folder)
from v0_3.auto_cleaner import AutoCleaner
from v0_3.cleaning_report import CleaningReportBuilder

# Import config from current version
from config import REPORT_CONFIG

class MasterAgentV3:
    """
    Master orchestrator with auto-cleaning capability
    PIPELINE: Load → Analyze → Clean → Re-analyze → Report
    """
    
    def __init__(self, user_id: str = "ds_agent_system"):
        self.user_id = user_id
        self.memory = MemoryManager(user_id)
        self.llm = LlamaClient()
        self.trend_detector = TrendDetector()
    
    def analyze_csv(self, csv_path: str, auto_clean: bool = False, 
                   cleaning_mode: str = 'standard') -> dict:
        """
        Complete analysis pipeline with optional auto-cleaning
        
        Args:
            csv_path: Path to CSV file
            auto_clean: If True, automatically clean after analysis
            cleaning_mode: 'conservative', 'standard', or 'aggressive'
        
        Returns:
            Complete analysis results with cleaning report if applicable
        """
        
        # Validate file
        if not os.path.exists(csv_path):
            return {'error': f'File not found: {csv_path}'}
        
        dataset_name = os.path.basename(csv_path)
        
        print("=" * REPORT_CONFIG['separator_width'])
        print("AI DATA SCIENCE EMPLOYEE - MASTER PIPELINE")
        print("=" * REPORT_CONFIG['separator_width'])
        print(f"\n📊 Dataset: {dataset_name}")
        
        # Load data
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            print(f"   Rows: {len(df):,} | Columns: {df.shape[1]}")
        except Exception as e:
            return {'error': f'Failed to load CSV: {str(e)}'}
        
        # ==================== QUALITY ANALYSIS (v0.2) ====================
        
        print("\n" + "-" * REPORT_CONFIG['separator_width'])
        print("STEP 1: QUALITY ANALYSIS")
        print("-" * REPORT_CONFIG['separator_width'])
        
        analyzer = QualityAnalyzer(df)
        score, issues = analyzer.run()
        verdict = get_verdict(score, issues)
        
        # Count issues
        critical_count = len([i for i in issues if i['severity'] == 'CRITICAL'])
        high_count = len([i for i in issues if i['severity'] == 'HIGH'])
        medium_count = len([i for i in issues if i['severity'] == 'MEDIUM'])
        low_count = len([i for i in issues if i['severity'] == 'LOW'])
        
        print(f"\n⚖️  Quality Score: {score}/100")
        print(f"   Verdict: {verdict}")
        print(f"   Issues: {len(issues)} total")
        
        # Display issues
        self._display_issues(issues)
        
        # ==================== AUTO CLEANING (v0.3) ====================
        
        cleaning_report = None
        df_final = df
        score_final = score
        verdict_final = verdict
        
        if auto_clean and issues:
            print("\n" + "-" * REPORT_CONFIG['separator_width'])
            print("STEP 2: AUTO CLEANING")
            print("-" * REPORT_CONFIG['separator_width'])
            
            cleaner = AutoCleaner(df, issues, score)
            
            if cleaning_mode == 'conservative':
                cleaning_report = cleaner.clean_conservative()
            elif cleaning_mode == 'aggressive':
                cleaning_report = cleaner.clean_aggressive()
            else:
                cleaning_report = cleaner.clean()
            
            # Update final results
            df_final = cleaning_report['cleaned_df']
            score_final = cleaning_report['after_score']
            verdict_final = get_verdict(score_final, [])
            
            # Display cleaning report
            CleaningReportBuilder.print_report(cleaning_report)
        
        # ==================== COMPARISON & TRENDS ====================
        
        past_summaries_raw = self.memory.get_analysis_history(limit=10)
        past_summaries = [self.memory.parse_summary(s) for s in past_summaries_raw]
        past_summaries = [s for s in past_summaries if s is not None]
        
        comparison_text = ""
        trends_text = ""
        
        if past_summaries:
            print("\n" + "-" * REPORT_CONFIG['separator_width'])
            print("HISTORICAL COMPARISON")
            print("-" * REPORT_CONFIG['separator_width'] + "\n")
            
            comparator = DatasetComparator(score_final, issues)
            comparison = comparator.compare_to_history(past_summaries)
            comparison_text = comparator.generate_comparison_text(comparison)
            print(comparison_text)
            
            past_scores = self.memory.get_recent_scores(limit=10)
            if past_scores:
                past_scores.append(score_final)
                trend = self.trend_detector.detect_trends(past_scores)
                trends_text = self.trend_detector.generate_trend_text(trend)
                print("\n" + trends_text)
        
        # ==================== LLM EXPLANATION ====================
        
        print("\n" + "-" * REPORT_CONFIG['separator_width'])
        print("ANALYSIS SUMMARY")
        print("-" * REPORT_CONFIG['separator_width'] + "\n")
        
        past_context = None
        if past_summaries:
            avg_score = sum(s['score'] for s in past_summaries) / len(past_summaries)
            past_context = f"Previous {len(past_summaries)} datasets averaged {avg_score:.1f}/100"
        
        explanation = self.llm.explain_quality_report(
            score=score_final,
            verdict=verdict_final,
            issues=issues,
            df_shape=df_final.shape,
            past_context=past_context
        )
        print(explanation)
        
        # ==================== MEMORY STORAGE ====================
        
        self.memory.store_analysis(
            dataset_name=dataset_name,
            score=score_final,
            verdict=verdict_final,
            n_rows=len(df_final),
            n_cols=df_final.shape[1],
            critical_issues=critical_count,
            high_issues=high_count,
            total_issues=len(issues)
        )
        
        print("\n" + "=" * REPORT_CONFIG['separator_width'])
        
        # Return results
        result = {
            'dataset_name': dataset_name,
            'original_score': score,
            'original_verdict': verdict,
            'final_score': score_final,
            'final_verdict': verdict_final,
            'n_rows': len(df_final),
            'n_cols': df_final.shape[1],
            'issues': issues,
            'critical_count': critical_count,
            'high_count': high_count,
            'medium_count': medium_count,
            'low_count': low_count,
            'comparison': comparison_text,
            'trends': trends_text,
            'explanation': explanation,
            'cleaned': auto_clean,
            'cleaning_report': cleaning_report,
            'final_df': df_final
        }
        
        return result
    
    def _display_issues(self, issues: list):
        """Display issues grouped by severity"""
        for severity in ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']:
            sev_issues = [i for i in issues if i['severity'] == severity]
            if sev_issues:
                print(f"\n{severity} ({len(sev_issues)}):")
                for issue in sev_issues:
                    print(f"  • {issue['column']}: {issue['metric']}")


# ==================== USAGE ====================

if __name__ == "__main__":
    
    csv_path = r"..\datasets\Reservoir_NameBasin_RegionLocatio.csv"
    
    # Initialize agent
    agent = MasterAgentV3()
    
    # Run with auto-cleaning
    result = agent.analyze_csv(csv_path, auto_clean=True, cleaning_mode='standard')
    
    # Access cleaned data
    if result.get('cleaned'):
        df_cleaned = result['final_df']
        print(f"\n✓ Cleaned dataset available: {df_cleaned.shape}")