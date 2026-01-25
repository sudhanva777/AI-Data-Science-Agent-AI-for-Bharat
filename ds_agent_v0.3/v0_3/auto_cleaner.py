"""
AI Data Science Employee v0.3 - Auto Cleaner
Main cleaning orchestration engine
CRITICAL: Deterministic, safe, traceable operations only
"""

import pandas as pd
import sys
import os
from typing import List, Dict

# Add parent directory for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v0_3.cleaning_rules import CleaningRules
from v0_3.cleaning_report import CleaningReportBuilder
from agents.quality_agent import QualityAnalyzer, get_verdict

class AutoCleaner:
    """
    Automated data cleaning engine
    PHILOSOPHY: Execute only safe, deterministic cleaning actions
    """
    
    def __init__(self, df: pd.DataFrame, issues: List[Dict], before_score: float):
        """
        Initialize cleaner
        
        Args:
            df: Raw DataFrame to clean
            issues: List of issues from v0.2 QualityAnalyzer
            before_score: Quality score before cleaning
        """
        self.df = df.copy()  # Never modify original
        self.issues = issues
        self.before_score = before_score
        
        self.rules = CleaningRules()
        self.report_builder = CleaningReportBuilder(df, before_score)
    
    def clean(self) -> Dict:
        """
        Execute automated cleaning pipeline
        Returns: Cleaning report dictionary
        """
        
        print("\n🧹 Starting automated cleaning...")
        
        df_cleaned = self.df.copy()
        
        # Sort issues by severity (process critical first)
        severity_order = {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'LOW': 3}
        sorted_issues = sorted(
            self.issues, 
            key=lambda x: severity_order.get(x['severity'], 999)
        )
        
        # Process each issue
        for issue in sorted_issues:
            issue_type = issue['issue_type']
            column = issue.get('column')
            severity = issue.get('severity')
            
            # Skip if column already removed
            if issue_type != 'DUPLICATE_ROWS' and column and column not in df_cleaned.columns:
                continue
            
            # Route to appropriate handler
            if issue_type == 'DUPLICATE_ROWS':
                df_cleaned, action = self.rules.handle_duplicates(df_cleaned)
                self.report_builder.add_action(action)
            
            elif issue_type == 'CONSTANT':
                df_cleaned, action = self.rules.handle_constant_columns(df_cleaned, column)
                self.report_builder.add_action(action)
            
            elif issue_type == 'MISSING_HIGH':
                # Drop if severity is HIGH or CRITICAL
                if severity in ['HIGH', 'CRITICAL']:
                    missing_pct = df_cleaned[column].isna().mean()
                    df_cleaned, action = self.rules.handle_high_missing_column(
                        df_cleaned, column, missing_pct
                    )
                    self.report_builder.add_action(action)
            
            elif issue_type == 'MISSING_MODERATE':
                # Impute based on column type
                if column in df_cleaned.select_dtypes(include=['int64', 'float64']).columns:
                    df_cleaned, action = self.rules.handle_moderate_missing_numeric(
                        df_cleaned, column
                    )
                else:
                    df_cleaned, action = self.rules.handle_moderate_missing_categorical(
                        df_cleaned, column
                    )
                self.report_builder.add_action(action)
            
            elif issue_type == 'MIXED_TYPES':
                df_cleaned, action = self.rules.handle_mixed_types(df_cleaned, column)
                self.report_builder.add_action(action)
            
            elif issue_type == 'LIKELY_IDENTIFIER':
                action = self.rules.handle_identifiers(column)
                self.report_builder.add_action(action)
            
            elif issue_type == 'HIGH_CARDINALITY':
                unique_count = df_cleaned[column].nunique()
                action = self.rules.handle_high_cardinality(column, unique_count)
                self.report_builder.add_action(action)
        
        # Recompute quality score on cleaned data
        print("🔍 Recomputing quality score...")
        analyzer = QualityAnalyzer(df_cleaned)
        after_score, new_issues = analyzer.run()
        
        # Build final report
        report = self.report_builder.finalize(df_cleaned, after_score)
        
        print(f"✓ Cleaning complete: {self.before_score:.1f} → {after_score:.1f}")
        
        return report
    
    def clean_conservative(self) -> Dict:
        """
        Conservative cleaning: only duplicates and constants
        Use when you want minimal intervention
        """
        
        print("\n🧹 Starting conservative cleaning (duplicates + constants only)...")
        
        df_cleaned = self.df.copy()
        
        for issue in self.issues:
            issue_type = issue['issue_type']
            column = issue.get('column')
            
            if column and column not in df_cleaned.columns:
                continue
            
            if issue_type == 'DUPLICATE_ROWS':
                df_cleaned, action = self.rules.handle_duplicates(df_cleaned)
                self.report_builder.add_action(action)
            
            elif issue_type == 'CONSTANT':
                df_cleaned, action = self.rules.handle_constant_columns(df_cleaned, column)
                self.report_builder.add_action(action)
        
        # Recompute quality
        analyzer = QualityAnalyzer(df_cleaned)
        after_score, new_issues = analyzer.run()
        
        report = self.report_builder.finalize(df_cleaned, after_score)
        
        print(f"✓ Conservative cleaning complete: {self.before_score:.1f} → {after_score:.1f}")
        
        return report
    
    def clean_aggressive(self) -> Dict:
        """
        Aggressive cleaning: includes dropping high-cardinality columns
        Use with caution - may drop legitimate features
        """
        
        # First run standard cleaning
        report = self.clean()
        
        df_cleaned = report['cleaned_df']
        
        # Additionally drop high-cardinality columns
        print("\n⚠️  Applying aggressive cleaning (dropping high-cardinality)...")
        
        for issue in self.issues:
            if issue['issue_type'] == 'HIGH_CARDINALITY':
                column = issue.get('column')
                if column and column in df_cleaned.columns:
                    df_cleaned = df_cleaned.drop(columns=[column])
                    action = {
                        'action_type': 'DROP_HIGH_CARDINALITY',
                        'column': column,
                        'description': f"Dropped high-cardinality column '{column}'"
                    }
                    self.report_builder.add_action(action)
        
        # Recompute quality
        analyzer = QualityAnalyzer(df_cleaned)
        after_score, new_issues = analyzer.run()
        
        report = self.report_builder.finalize(df_cleaned, after_score)
        
        print(f"✓ Aggressive cleaning complete: {self.before_score:.1f} → {after_score:.1f}")
        
        return report