"""
AI Data Science Employee v0.3 - Cleaning Rules
Deterministic, safe data cleaning operations
CRITICAL: All operations are traceable and reversible in concept
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

class CleaningRules:
    """
    Pure deterministic cleaning operations
    PHILOSOPHY: Safe transformations only, no domain guessing
    """
    
    @staticmethod
    def handle_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Remove duplicate rows
        Returns: (cleaned_df, action_log)
        """
        initial_rows = len(df)
        df_cleaned = df.drop_duplicates()
        rows_removed = initial_rows - len(df_cleaned)
        
        action = {
            'action_type': 'REMOVE_DUPLICATES',
            'rows_removed': rows_removed,
            'description': f"Removed {rows_removed} duplicate rows"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_constant_columns(df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Drop columns with single unique value (zero variance)
        Returns: (cleaned_df, action_log)
        """
        unique_val = df[column].unique()[0] if len(df[column].unique()) > 0 else None
        df_cleaned = df.drop(columns=[column])
        
        action = {
            'action_type': 'DROP_CONSTANT',
            'column': column,
            'unique_value': str(unique_val),
            'description': f"Dropped column '{column}' (constant value: {unique_val})"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_high_missing_column(df: pd.DataFrame, column: str, 
                                   missing_pct: float) -> Tuple[pd.DataFrame, Dict]:
        """
        Drop columns with >30% missing values
        Returns: (cleaned_df, action_log)
        """
        df_cleaned = df.drop(columns=[column])
        
        action = {
            'action_type': 'DROP_HIGH_MISSING',
            'column': column,
            'missing_pct': round(missing_pct * 100, 1),
            'description': f"Dropped column '{column}' ({missing_pct*100:.1f}% missing)"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_moderate_missing_numeric(df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Impute moderate missing values (10-30%) in numeric columns with median
        Returns: (cleaned_df, action_log)
        """
        missing_count = df[column].isna().sum()
        median_value = df[column].median()
        
        df_cleaned = df.copy()
        df_cleaned[column] = df_cleaned[column].fillna(median_value)
        
        action = {
            'action_type': 'IMPUTE_MEDIAN',
            'column': column,
            'missing_count': int(missing_count),
            'fill_value': float(median_value),
            'description': f"Imputed {missing_count} missing values in '{column}' with median ({median_value})"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_moderate_missing_categorical(df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Impute moderate missing values (10-30%) in categorical columns with mode
        Returns: (cleaned_df, action_log)
        """
        missing_count = df[column].isna().sum()
        mode_value = df[column].mode()[0] if len(df[column].mode()) > 0 else "UNKNOWN"
        
        df_cleaned = df.copy()
        df_cleaned[column] = df_cleaned[column].fillna(mode_value)
        
        action = {
            'action_type': 'IMPUTE_MODE',
            'column': column,
            'missing_count': int(missing_count),
            'fill_value': str(mode_value),
            'description': f"Imputed {missing_count} missing values in '{column}' with mode ('{mode_value}')"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_mixed_types(df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Handle mixed-type columns by coercing to numeric if mostly numeric
        Safe operation: converts to numeric, errors become NaN
        Returns: (cleaned_df, action_log)
        """
        # Sample to check numeric dominance
        sample = df[column].dropna().astype(str).head(200)
        
        if len(sample) == 0:
            return df, {
                'action_type': 'SKIP_MIXED_TYPE',
                'column': column,
                'description': f"Skipped '{column}' (empty after dropping NaN)"
            }
        
        # Check what % are purely numeric
        numeric_like = sample.str.match(r'^\s*-?\d+(\.\d+)?\s*$').mean()
        
        df_cleaned = df.copy()
        
        # If >80% numeric, coerce to numeric
        if numeric_like > 0.8:
            original_dtype = df[column].dtype
            df_cleaned[column] = pd.to_numeric(df_cleaned[column], errors='coerce')
            coerced_na = df_cleaned[column].isna().sum() - df[column].isna().sum()
            
            action = {
                'action_type': 'COERCE_TO_NUMERIC',
                'column': column,
                'numeric_pct': round(numeric_like * 100, 1),
                'values_coerced_to_na': int(coerced_na),
                'description': f"Converted '{column}' to numeric ({numeric_like*100:.0f}% numeric-like, {coerced_na} non-numeric → NaN)"
            }
        else:
            # Keep as text, just flag
            action = {
                'action_type': 'FLAG_MIXED_TYPE',
                'column': column,
                'numeric_pct': round(numeric_like * 100, 1),
                'description': f"Flagged '{column}' as mixed-type ({numeric_like*100:.0f}% numeric-like, kept as text)"
            }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_identifiers(column: str) -> Dict:
        """
        Mark identifier columns for exclusion from analysis
        Does NOT drop them - they may be needed for joins
        Returns: action_log only (no df modification)
        """
        action = {
            'action_type': 'EXCLUDE_IDENTIFIER',
            'column': column,
            'description': f"Excluded '{column}' from statistical analysis (likely identifier)"
        }
        
        return action
    
    @staticmethod
    def handle_high_cardinality(column: str, unique_count: int) -> Dict:
        """
        Flag high-cardinality columns for review
        Does NOT auto-drop - may be legitimate features
        Returns: action_log only (no df modification)
        """
        action = {
            'action_type': 'FLAG_HIGH_CARDINALITY',
            'column': column,
            'unique_count': unique_count,
            'description': f"Flagged '{column}' for review ({unique_count:,} unique values)"
        }
        
        return action