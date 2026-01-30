"""
AI Data Science Employee v0.2 - Quality Agent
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
        
        score = self.compute_score()
        return score, self.issues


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