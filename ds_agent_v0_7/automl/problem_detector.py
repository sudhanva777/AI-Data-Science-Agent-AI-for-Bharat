"""
AI Data Science Employee v0.7 - Problem Type Detector

Automatically detects ML problem type from target variable:
- Binary classification
- Multiclass classification  
- Regression
- Time-series regression
"""

import pandas as pd
import numpy as np
from typing import Optional


class ProblemDetector:
    """
    Automatically detect ML problem type from target variable.
    """
    
    # Time-related column name patterns
    TIME_INDICATORS = ['date', 'time', 'datetime', 'timestamp', 'period', 'year', 'month', 'day']
    
    @staticmethod
    def detect(
        df: pd.DataFrame, 
        target_col: str,
        multiclass_threshold: int = 20
    ) -> str:
        """
        Detect problem type from target variable.
        
        Args:
            df: DataFrame containing target column
            target_col: Name of target column
            multiclass_threshold: Max unique values for multiclass classification
            
        Returns:
            Problem type string:
            - 'binary_classification'
            - 'multiclass_classification'
            - 'regression'
            - 'time_series_regression'
        """
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame")
        
        target = df[target_col]
        
        # Check for time series indicators
        has_time_column = ProblemDetector._has_time_column(df, target_col)
        
        # Check target type
        if pd.api.types.is_numeric_dtype(target):
            # Numeric target - could be regression or encoded classification
            n_unique = target.nunique()
            
            # If very few unique values, might be encoded classification
            if n_unique == 2:
                return 'binary_classification'
            elif n_unique <= multiclass_threshold and n_unique < len(target) * 0.05:
                # Few unique values relative to dataset size
                return 'multiclass_classification'
            else:
                # True regression
                if has_time_column:
                    return 'time_series_regression'
                return 'regression'
        
        else:
            # Categorical/string target
            n_unique = target.nunique()
            
            if n_unique == 2:
                return 'binary_classification'
            elif n_unique <= multiclass_threshold:
                return 'multiclass_classification'
            else:
                # Too many classes - treat as regression or raise warning
                print(f"⚠️ Warning: {n_unique} unique values in categorical target")
                print("   Consider treating as regression or reducing classes")
                return 'multiclass_classification'
    
    @staticmethod
    def _has_time_column(df: pd.DataFrame, target_col: str) -> bool:
        """
        Check if DataFrame has time-related columns.
        
        Args:
            df: DataFrame to check
            target_col: Target column to exclude
            
        Returns:
            True if time columns detected
        """
        for col in df.columns:
            if col == target_col:
                continue
            
            # Check column name
            col_lower = col.lower()
            if any(indicator in col_lower for indicator in ProblemDetector.TIME_INDICATORS):
                return True
            
            # Check dtype
            if df[col].dtype == 'datetime64[ns]':
                return True
            
            # Try to parse as datetime
            if df[col].dtype == 'object':
                try:
                    sample = df[col].dropna().head(10)
                    if len(sample) > 0:
                        pd.to_datetime(sample)
                        return True
                except:
                    pass
        
        return False
    
    @staticmethod
    def get_metrics_for_problem(problem_type: str) -> dict:
        """
        Get recommended evaluation metrics for problem type.
        
        Args:
            problem_type: Problem type string
            
        Returns:
            Dict with primary and secondary metrics
        """
        metrics = {
            'binary_classification': {
                'primary': 'roc_auc',
                'secondary': ['accuracy', 'f1', 'precision', 'recall'],
                'sklearn_scoring': 'roc_auc'
            },
            'multiclass_classification': {
                'primary': 'f1_macro',
                'secondary': ['accuracy', 'f1_weighted'],
                'sklearn_scoring': 'f1_macro'
            },
            'regression': {
                'primary': 'rmse',
                'secondary': ['mae', 'r2', 'mape'],
                'sklearn_scoring': 'neg_root_mean_squared_error'
            },
            'time_series_regression': {
                'primary': 'rmse',
                'secondary': ['mae', 'r2', 'mape'],
                'sklearn_scoring': 'neg_root_mean_squared_error'
            }
        }
        
        return metrics.get(problem_type, metrics['regression'])
