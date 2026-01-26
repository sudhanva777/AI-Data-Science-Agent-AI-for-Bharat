"""
AI Data Science Employee v0.3 - Cleaning Report (Advanced)
Standardized reporting for cleaning operations with advanced metrics
"""

import pandas as pd
from typing import List, Dict

class CleaningReportBuilder:
    """
    Builds structured cleaning reports with advanced metrics
    PHILOSOPHY: Full transparency of all actions
    """
    
    def __init__(self, original_df: pd.DataFrame, before_score: float):
        self.original_shape = original_df.shape
        self.before_score = before_score
        
        # Tracking lists (existing)
        self.actions_log = []
        self.columns_removed = []
        self.columns_imputed = []
        self.excluded_from_analysis = []
        self.flagged_for_review = []
        
        # NEW: Advanced tracking
        self.columns_normalized = []  # Text normalization
        self.outliers_removed_count = 0  # Total outliers removed
        self.invalid_range_fixes = []  # Range validation fixes
    
    def add_action(self, action: Dict):
        """Record a cleaning action with advanced tracking"""
        
        action_type = action.get('action_type', 'UNKNOWN')
        column = action.get('column', None)
        description = action.get('description', 'No description')
        
        # Add to main log
        self.actions_log.append(description)
        
        # Track by category (existing)
        if action_type in ['DROP_CONSTANT', 'DROP_HIGH_MISSING']:
            if column:
                self.columns_removed.append(column)
        
        elif action_type in ['IMPUTE_MEDIAN', 'IMPUTE_MODE']:
            if column:
                self.columns_imputed.append(column)
        
        elif action_type == 'EXCLUDE_IDENTIFIER':
            if column:
                self.excluded_from_analysis.append(column)
        
        elif action_type == 'FLAG_HIGH_CARDINALITY':
            if column:
                self.flagged_for_review.append(column)
        
        # NEW: Advanced action tracking
        elif action_type == 'REMOVE_OUTLIERS_IQR':
            if column:
                rows_removed = action.get('rows_removed', 0)
                self.outliers_removed_count += rows_removed
        
        elif action_type == 'NORMALIZE_TEXT':
            if column:
                self.columns_normalized.append(column)
        
        elif action_type == 'FIX_INVALID_RANGE':
            if column:
                self.invalid_range_fixes.append({
                    'column': column,
                    'values_fixed': action.get('values_set_to_nan', 0),
                    'valid_range': action.get('valid_range', 'N/A')
                })
    
    def finalize(self, cleaned_df: pd.DataFrame, after_score: float) -> Dict:
        """
        Generate final cleaning report with advanced metrics
        Returns structured dictionary
        """
        
        cleaned_shape = cleaned_df.shape
        rows_removed = self.original_shape[0] - cleaned_shape[0]
        quality_improvement = after_score - self.before_score
        
        report = {
            # Existing metrics
            'original_shape': self.original_shape,
            'cleaned_shape': cleaned_shape,
            'rows_removed': rows_removed,
            'columns_removed': self.columns_removed,
            'columns_imputed': self.columns_imputed,
            'excluded_from_analysis': self.excluded_from_analysis,
            'flagged_for_review': self.flagged_for_review,
            'actions_log': self.actions_log,
            'before_score': round(self.before_score, 1),
            'after_score': round(after_score, 1),
            'quality_improvement': round(quality_improvement, 1),
            'cleaned_df': cleaned_df,
            
            # NEW: Advanced metrics
            'columns_normalized': self.columns_normalized,
            'outliers_removed_count': self.outliers_removed_count,
            'invalid_range_fixes': self.invalid_range_fixes,
        }
        
        return report
    
    @staticmethod
    def print_report(report: Dict):
        """
        Print human-readable cleaning report with advanced metrics
        """
        print("\n" + "=" * 70)
        print("AUTO CLEANING REPORT")
        print("=" * 70)
        
        print(f"\n📊 DATASET TRANSFORMATION")
        print(f"   Original: {report['original_shape'][0]:,} rows × {report['original_shape'][1]} columns")
        print(f"   Cleaned:  {report['cleaned_shape'][0]:,} rows × {report['cleaned_shape'][1]} columns")
        print(f"   Removed:  {report['rows_removed']} rows, {len(report['columns_removed'])} columns")
        
        print(f"\n📈 QUALITY IMPROVEMENT")
        print(f"   Before: {report['before_score']}/100")
        print(f"   After:  {report['after_score']}/100")
        
        improvement = report['quality_improvement']
        if improvement > 0:
            print(f"   Change: +{improvement} points ✓")
        elif improvement < 0:
            print(f"   Change: {improvement} points ⚠")
        else:
            print(f"   Change: No change")
        
        print(f"\n🔧 ACTIONS PERFORMED ({len(report['actions_log'])})")
        for i, action in enumerate(report['actions_log'], 1):
            print(f"   {i}. {action}")
        
        if report['columns_removed']:
            print(f"\n❌ COLUMNS REMOVED ({len(report['columns_removed'])})")
            for col in report['columns_removed']:
                print(f"   • {col}")
        
        if report['columns_imputed']:
            print(f"\n🔄 COLUMNS IMPUTED ({len(report['columns_imputed'])})")
            for col in report['columns_imputed']:
                print(f"   • {col}")
        
        # NEW: Advanced report sections
        if report.get('columns_normalized'):
            print(f"\n✨ TEXT COLUMNS NORMALIZED ({len(report['columns_normalized'])})")
            for col in report['columns_normalized']:
                print(f"   • {col}")
        
        if report.get('outliers_removed_count', 0) > 0:
            print(f"\n📉 OUTLIERS REMOVED")
            print(f"   Total rows removed: {report['outliers_removed_count']}")
        
        if report.get('invalid_range_fixes'):
            print(f"\n🔢 INVALID RANGE FIXES ({len(report['invalid_range_fixes'])})")
            for fix in report['invalid_range_fixes']:
                print(f"   • {fix['column']}: {fix['values_fixed']} values set to NaN (valid range: {fix['valid_range']})")
        
        if report['excluded_from_analysis']:
            print(f"\n🚫 EXCLUDED FROM ANALYSIS ({len(report['excluded_from_analysis'])})")
            for col in report['excluded_from_analysis']:
                print(f"   • {col}")
        
        if report['flagged_for_review']:
            print(f"\n⚠️  FLAGGED FOR REVIEW ({len(report['flagged_for_review'])})")
            for col in report['flagged_for_review']:
                print(f"   • {col}")
        
        print("\n" + "=" * 70)