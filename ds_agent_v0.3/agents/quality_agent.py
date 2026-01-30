"""
AI Data Science Employee v0.2/v0.3 - Quality Agent
Pure computational data quality analysis
CRITICAL: NO LLM in decision logic, only in explanation
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ds_agent_v0_2.config import THRESHOLDS, SCORE_WEIGHTS, VERDICT_THRESHOLDS

class QualityAnalyzer:
    """
    Pure computational data quality engine
    PHILOSOPHY: Math only, zero LLM involvement
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.n_rows = len(df)
        self.n_cols = df.shape[1]
        self.issues = []
    
    def _add_issue(self, column: str, issue_type: str, severity: str, 
                   metric: str, action: str):
        """Record a data quality issue"""
        self.issues.append({
            'column': column,
            'issue_type': issue_type,
            'severity': severity,
            'metric': metric,
            'suggested_action': action
        })
    
    # ==================== QUALITY CHECKS ====================
    
    def check_missing(self):
        """Detect missing values at column level"""
        for col in self.df.columns:
            pct = self.df[col].isna().mean()
            
            if pct >= THRESHOLDS['missing_critical']:
                self._add_issue(
                    col, 'MISSING_HIGH', 'CRITICAL',
                    f"{pct:.1%} missing", 
                    "Drop column or replace with valid feature"
                )
            elif pct >= THRESHOLDS['missing_high']:
                self._add_issue(
                    col, 'MISSING_HIGH', 'HIGH',
                    f"{pct:.1%} missing", 
                    "Impute or drop rows"
                )
            elif pct >= THRESHOLDS['missing_moderate']:
                self._add_issue(
                    col, 'MISSING_MODERATE', 'MEDIUM',
                    f"{pct:.1%} missing", 
                    "Impute with median/mode"
                )
    
    def check_duplicates(self):
        """Detect duplicate rows"""
        dup_pct = self.df.duplicated().mean()
        if dup_pct >= THRESHOLDS['duplicate_threshold']:
            self._add_issue(
                'DATASET', 'DUPLICATE_ROWS', 'HIGH',
                f"{dup_pct:.1%} duplicate rows ({self.df.duplicated().sum():,} rows)",
                "Remove duplicates with df.drop_duplicates()"
            )
    
    def check_constant_columns(self):
        """Detect columns with single unique value"""
        for col in self.df.columns:
            if self.df[col].nunique(dropna=False) == 1:
                self._add_issue(
                    col, 'CONSTANT', 'HIGH',
                    "Single unique value (zero variance)",
                    "Drop column - provides no information"
                )
    
    def check_high_cardinality(self):
        """Detect categorical columns with excessive unique values"""
        for col in self.df.select_dtypes(include=['object', 'string']):
            n_unique = self.df[col].nunique()
            unique_ratio = n_unique / self.n_rows
            
            if (n_unique > THRESHOLDS['cardinality_absolute'] 
                and unique_ratio > THRESHOLDS['cardinality_ratio']):
                self._add_issue(
                    col, 'HIGH_CARDINALITY', 'MEDIUM',
                    f"{n_unique:,} unique values ({unique_ratio:.1%} of rows)",
                    "Consider target encoding or dropping if likely ID"
                )
    
    def check_mixed_types(self):
        """
        Detect columns with mixed numeric/text patterns
        Uses numeric dominance ratio to avoid false positives
        """
        for col in self.df.select_dtypes(include=['object', 'string']):
            sample = self.df[col].dropna().astype(str).head(200)
            
            if len(sample) == 0:
                continue
            
            # Check what % of values are purely numeric
            numeric_like = sample.str.match(r'^\s*-?\d+(\.\d+)?\s*$').mean()
            
            # Flag only if ambiguous (20-80% numeric)
            if THRESHOLDS['mixed_type_lower'] < numeric_like < THRESHOLDS['mixed_type_upper']:
                self._add_issue(
                    col, 'MIXED_TYPES', 'HIGH',
                    f"{numeric_like:.0%} values are numeric-like",
                    "Parse to numeric or split into separate columns"
                )
    
    def check_likely_identifiers(self):
        """
        Detect numeric columns that are likely IDs
        Only checks on datasets with 1000+ rows to avoid false positives
        """
        if self.n_rows < THRESHOLDS['min_rows_for_id_check']:
            return
        
        for col in self.df.select_dtypes(include=['int64', 'float64']):
            uniqueness = self.df[col].nunique() / self.n_rows
            
            if uniqueness > 0.9:
                self._add_issue(
                    col, 'LIKELY_IDENTIFIER', 'LOW',
                    f"{uniqueness:.1%} unique values (likely ID)",
                    "Exclude from statistical analysis and modeling"
                )
    
    # ==================== v0.3 NEW QUALITY CHECKS ====================
    
    def check_outliers(self):
        """
        Detect outliers using IQR method (numeric columns only)
        Triggers if >3% outliers detected
        """
        for col in self.df.select_dtypes(include=['int64', 'float64']):
            # Skip columns with insufficient data
            clean_data = self.df[col].dropna()
            if len(clean_data) < 10:  # Need reasonable sample size
                continue
            
            # Compute IQR bounds
            Q1 = clean_data.quantile(0.25)
            Q3 = clean_data.quantile(0.75)
            IQR = Q3 - Q1
            
            # Skip if IQR is zero (constant column already caught)
            if IQR == 0:
                continue
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Count outliers
            outliers = (clean_data < lower_bound) | (clean_data > upper_bound)
            outlier_pct = outliers.mean()
            
            # Trigger if >3% outliers
            if outlier_pct > 0.03:
                severity = 'HIGH' if outlier_pct > 0.10 else 'MEDIUM'
                self._add_issue(
                    col, 'OUTLIERS', severity,
                    f"{outlier_pct:.1%} outliers detected (IQR method)",
                    "Remove outliers using IQR or winsorize extreme values"
                )
    
    def check_text_quality(self):
        """
        Detect text noise: leading/trailing/multiple spaces
        Triggers if >10% entries are messy
        """
        for col in self.df.select_dtypes(include=['object', 'string']):
            clean_data = self.df[col].dropna().astype(str)
            
            if len(clean_data) == 0:
                continue
            
            # Detect various text quality issues
            has_leading_space = clean_data.str.match(r'^\s+')
            has_trailing_space = clean_data.str.match(r'\s+$')
            has_multiple_spaces = clean_data.str.contains(r'\s{2,}', regex=True)
            
            # Combine all noise patterns
            messy = has_leading_space | has_trailing_space | has_multiple_spaces
            messy_pct = messy.mean()
            
            # Trigger if >10% messy
            if messy_pct > 0.10:
                self._add_issue(
                    col, 'TEXT_NOISE', 'MEDIUM',
                    f"{messy_pct:.1%} entries have whitespace issues",
                    "Strip whitespace and normalize spacing"
                )
    
    def check_numeric_ranges(self):
        """
        Detect negative values in numeric columns
        Assumes most numeric data should be non-negative (common in business data)
        Triggers if >0% negative values found
        """
        for col in self.df.select_dtypes(include=['int64', 'float64']):
            clean_data = self.df[col].dropna()
            
            if len(clean_data) == 0:
                continue
            
            # Count negative values
            negative = clean_data < 0
            negative_pct = negative.mean()
            
            # Trigger if any negative values exist
            if negative_pct > 0:
                severity = 'HIGH' if negative_pct > 0.05 else 'MEDIUM'
                self._add_issue(
                    col, 'INVALID_RANGE', severity,
                    f"{negative_pct:.1%} values are negative",
                    "Validate domain constraints or set invalid values to NaN"
                )
    
    # ==================== SCORING ENGINE ====================
    
    def compute_score(self) -> float:
        """
        Calculate data quality score (0-100)
        Avoids double-penalizing the same issue
        """
        score = 100.0
        
        # Global penalties (computed once)
        total_missing_pct = self.df.isna().sum().sum() / self.df.size
        score -= total_missing_pct * 100 * SCORE_WEIGHTS['missing_pct']
        
        dup_pct = self.df.duplicated().mean()
        score -= dup_pct * 100 * SCORE_WEIGHTS['duplicate_pct']
        
        # Structural issue penalties (per-column, non-duplicate)
        for issue in self.issues:
            itype = issue['issue_type'].lower()
            
            # Only penalize structural issues, not already-counted global ones
            if itype in {'constant', 'high_cardinality', 'mixed_types', 'likely_identifier'}:
                score -= SCORE_WEIGHTS.get(itype, 0)
        
        return max(0.0, round(score, 1))
    
    # ==================== EXECUTION ====================
    
    def run(self) -> Tuple[float, List[Dict]]:
        """Execute all quality checks and return score + issues"""
        self.check_missing()
        self.check_duplicates()
        self.check_constant_columns()
        self.check_high_cardinality()
        self.check_mixed_types()
        self.check_likely_identifiers()
        
        # v0.3 NEW CHECKS
        self.check_outliers()
        self.check_text_quality()
        self.check_numeric_ranges()
        
        score = self.compute_score()
        return score, self.issues
    
    # ==================== v0.3 ENHANCEMENTS ====================
    
    def get_issues_by_severity(self) -> Dict[str, List[Dict]]:
        """
        Group issues by severity for easier processing
        Useful for v0.3 cleaning prioritization and reporting
        """
        grouped = {
            'CRITICAL': [],
            'HIGH': [],
            'MEDIUM': [],
            'LOW': []
        }
        
        for issue in self.issues:
            severity = issue.get('severity', 'LOW')
            if severity in grouped:
                grouped[severity].append(issue)
        
        return grouped
    
    def get_issues_by_type(self) -> Dict[str, List[Dict]]:
        """
        Group issues by issue type for observability
        Useful for understanding distribution of quality problems
        """
        grouped = {}
        
        for issue in self.issues:
            issue_type = issue.get('issue_type', 'UNKNOWN')
            if issue_type not in grouped:
                grouped[issue_type] = []
            grouped[issue_type].append(issue)
        
        return grouped
    
    def get_cleanable_issues(self) -> List[Dict]:
        """
        Return only issues that v0.3 AutoCleaner can handle
        Filters out issues that require manual intervention
        
        UPDATED: Includes new v0.3 issue types
        """
        cleanable_types = {
            # Original cleanable types
            'DUPLICATE_ROWS',
            'CONSTANT',
            'MISSING_HIGH',
            'MISSING_MODERATE',
            'MIXED_TYPES',
            'LIKELY_IDENTIFIER',
            # v0.3 new cleanable types
            'OUTLIERS',
            'TEXT_NOISE',
            'INVALID_RANGE'
        }
        
        cleanable = [
            issue for issue in self.issues 
            if issue['issue_type'] in cleanable_types
        ]
        
        return cleanable
    
    def get_summary_stats(self) -> Dict:
        """
        Get comprehensive summary statistics for reporting
        Useful for before/after comparisons and observability
        
        ENHANCED: Includes issue counts by severity and type
        """
        # Group issues by severity
        by_severity = self.get_issues_by_severity()
        
        # Group issues by type
        by_type = self.get_issues_by_type()
        
        # Build type count summary
        type_counts = {issue_type: len(issues) for issue_type, issues in by_type.items()}
        
        return {
            # Dataset dimensions
            'n_rows': self.n_rows,
            'n_cols': self.n_cols,
            
            # Total issue counts
            'total_issues': len(self.issues),
            
            # Issues by severity
            'critical_issues': len(by_severity['CRITICAL']),
            'high_issues': len(by_severity['HIGH']),
            'medium_issues': len(by_severity['MEDIUM']),
            'low_issues': len(by_severity['LOW']),
            
            # Issues by type (for observability)
            'issues_by_type': type_counts,
            
            # Cleanable vs non-cleanable
            'cleanable_issues': len(self.get_cleanable_issues()),
            
            # Global metrics
            'total_missing_pct': round(self.df.isna().sum().sum() / self.df.size * 100, 2),
            'duplicate_pct': round(self.df.duplicated().mean() * 100, 2)
        }


# ==================== VERDICT LOGIC ====================

def get_verdict(score: float, issues: List[Dict]) -> str:
    """
    Deterministic verdict based on score and issue severity
    NO LLM involvement
    """
    has_critical = any(i['severity'] == 'CRITICAL' for i in issues)
    has_high = any(i['severity'] == 'HIGH' for i in issues)
    
    if has_critical or score < VERDICT_THRESHOLDS['not_ready']:
        return "❌ NOT ANALYSIS-READY"
    elif has_high or score < VERDICT_THRESHOLDS['analysis_ready']:
        return "⚠️ USABLE BUT CLEAN FIRST"
    else:
        return "✅ ANALYSIS-READY"