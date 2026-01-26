"""
AI Data Science Employee v0.3 - Cleaning Rules (Advanced)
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
    
    # ==================== EXISTING RULES (UNCHANGED) ====================
    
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
    
    # ==================== NEW ADVANCED RULES ====================
    
    @staticmethod
    def handle_outliers_iqr(df: pd.DataFrame, column: str, 
                           iqr_multiplier: float = 1.5) -> Tuple[pd.DataFrame, Dict]:
        """
        Remove outliers using IQR method (Interquartile Range)
        Safe, deterministic statistical method
        
        Args:
            df: DataFrame to clean
            column: Numeric column name
            iqr_multiplier: Sensitivity (default 1.5 = standard, 3.0 = very conservative)
        
        Returns: (cleaned_df, action_log)
        """
        if column not in df.columns:
            return df, {
                'action_type': 'SKIP_OUTLIER',
                'column': column,
                'description': f"Skipped '{column}' (column not found)"
            }
        
        # Must be numeric
        if df[column].dtype not in ['int64', 'float64']:
            return df, {
                'action_type': 'SKIP_OUTLIER',
                'column': column,
                'description': f"Skipped '{column}' (not numeric)"
            }
        
        # Calculate IQR bounds
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - iqr_multiplier * IQR
        upper_bound = Q3 + iqr_multiplier * IQR
        
        # Count outliers
        outliers_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
        outliers_count = outliers_mask.sum()
        
        if outliers_count == 0:
            return df, {
                'action_type': 'SKIP_OUTLIER',
                'column': column,
                'description': f"No outliers detected in '{column}'"
            }
        
        # Remove outlier rows
        df_cleaned = df[~outliers_mask].copy()
        rows_removed = len(df) - len(df_cleaned)
        
        action = {
            'action_type': 'REMOVE_OUTLIERS_IQR',
            'column': column,
            'rows_removed': rows_removed,
            'outliers_count': int(outliers_count),
            'lower_bound': float(lower_bound),
            'upper_bound': float(upper_bound),
            'iqr_multiplier': iqr_multiplier,
            'description': f"Removed {rows_removed} rows with outliers in '{column}' (IQR bounds: {lower_bound:.2f} to {upper_bound:.2f})"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_text_normalization(df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Normalize text columns: strip whitespace + lowercase
        Safe operation, no data loss
        
        Args:
            df: DataFrame to clean
            column: Text column name
        
        Returns: (cleaned_df, action_log)
        """
        if column not in df.columns:
            return df, {
                'action_type': 'SKIP_TEXT_NORM',
                'column': column,
                'description': f"Skipped '{column}' (column not found)"
            }
        
        # Must be text/object type
        if df[column].dtype not in ['object', 'string']:
            return df, {
                'action_type': 'SKIP_TEXT_NORM',
                'column': column,
                'description': f"Skipped '{column}' (not text type)"
            }
        
        df_cleaned = df.copy()
        
        # Count values that will change
        original_values = df_cleaned[column].dropna().astype(str)
        normalized_values = original_values.str.strip().str.lower()
        changes_count = (original_values != normalized_values).sum()
        
        if changes_count == 0:
            return df, {
                'action_type': 'SKIP_TEXT_NORM',
                'column': column,
                'description': f"No normalization needed in '{column}'"
            }
        
        # Apply normalization
        df_cleaned[column] = df_cleaned[column].astype(str).str.strip().str.lower()
        
        action = {
            'action_type': 'NORMALIZE_TEXT',
            'column': column,
            'values_normalized': int(changes_count),
            'description': f"Normalized {changes_count} text values in '{column}' (strip + lowercase)"
        }
        
        return df_cleaned, action
    
    @staticmethod
    def handle_invalid_numeric_range(df: pd.DataFrame, column: str,
                                     min_valid: float = None, 
                                     max_valid: float = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Set out-of-range numeric values to NaN
        Safe operation: marks invalid data without deletion
        
        Args:
            df: DataFrame to clean
            column: Numeric column name
            min_valid: Minimum valid value (None = no lower bound)
            max_valid: Maximum valid value (None = no upper bound)
        
        Returns: (cleaned_df, action_log)
        """
        if column not in df.columns:
            return df, {
                'action_type': 'SKIP_RANGE',
                'column': column,
                'description': f"Skipped '{column}' (column not found)"
            }
        
        # Must be numeric
        if df[column].dtype not in ['int64', 'float64']:
            return df, {
                'action_type': 'SKIP_RANGE',
                'column': column,
                'description': f"Skipped '{column}' (not numeric)"
            }
        
        if min_valid is None and max_valid is None:
            return df, {
                'action_type': 'SKIP_RANGE',
                'column': column,
                'description': f"Skipped '{column}' (no range specified)"
            }
        
        df_cleaned = df.copy()
        
        # Build mask for invalid values
        invalid_mask = pd.Series(False, index=df.index)
        
        if min_valid is not None:
            invalid_mask |= (df_cleaned[column] < min_valid)
        
        if max_valid is not None:
            invalid_mask |= (df_cleaned[column] > max_valid)
        
        invalid_count = invalid_mask.sum()
        
        if invalid_count == 0:
            return df, {
                'action_type': 'SKIP_RANGE',
                'column': column,
                'description': f"No out-of-range values in '{column}'"
            }
        
        # Set invalid values to NaN
        df_cleaned.loc[invalid_mask, column] = np.nan
        
        range_str = ""
        if min_valid is not None and max_valid is not None:
            range_str = f"{min_valid} to {max_valid}"
        elif min_valid is not None:
            range_str = f">= {min_valid}"
        else:
            range_str = f"<= {max_valid}"
        
        action = {
            'action_type': 'FIX_INVALID_RANGE',
            'column': column,
            'values_set_to_nan': int(invalid_count),
            'valid_range': range_str,
            'min_valid': min_valid,
            'max_valid': max_valid,
            'description': f"Set {invalid_count} out-of-range values in '{column}' to NaN (valid range: {range_str})"
        }
        
        return df_cleaned, action