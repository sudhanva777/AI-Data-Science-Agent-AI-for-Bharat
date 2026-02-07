"""
AI Data Science Employee v0.7 - Smart Data Splitter

Problem-aware data splitting:
- Stratified split for classification
- Random split for regression
- Time-based split for time series (no shuffling)
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Union
from sklearn.model_selection import train_test_split, TimeSeriesSplit, StratifiedKFold, KFold


class SmartDataSplitter:
    """
    Problem-aware data splitting.
    
    Automatically chooses appropriate splitting strategy:
    - Classification: Stratified sampling to preserve class distribution
    - Regression: Random sampling
    - Time-series: Chronological split (no shuffling)
    """
    
    def __init__(
        self,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        n_cv_splits: int = 5
    ):
        """
        Initialize the data splitter.
        
        Args:
            test_size: Proportion of data for test set
            val_size: Proportion of data for validation set
            random_state: Random seed for reproducibility
            n_cv_splits: Number of cross-validation splits
        """
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.n_cv_splits = n_cv_splits
    
    def split(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        problem_type: str
    ) -> Dict:
        """
        Split data based on problem type.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            problem_type: Type of ML problem
            
        Returns:
            Dict with train/val/test splits and CV splitter
        """
        if problem_type == 'time_series_regression':
            return self._time_series_split(X, y)
        else:
            return self._cross_sectional_split(X, y, problem_type)
    
    def _time_series_split(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """
        Time-based split for time series data.
        
        No shuffling - maintains temporal order.
        Last portion used as test set.
        Uses walk-forward validation for CV.
        """
        n = len(X)
        test_size = int(self.test_size * n)
        val_size = int(self.val_size * n)
        
        # Ensure we have enough data
        if test_size < 10:
            test_size = max(1, int(n * 0.2))
        if val_size < 5:
            val_size = max(1, int(n * 0.1))
        
        # Split chronologically
        X_train_val = X.iloc[:-test_size].copy()
        y_train_val = y.iloc[:-test_size].copy()
        X_test = X.iloc[-test_size:].copy()
        y_test = y.iloc[-test_size:].copy()
        
        # Further split train_val into train and val
        if val_size > 0 and len(X_train_val) > val_size:
            X_train = X_train_val.iloc[:-val_size].copy()
            y_train = y_train_val.iloc[:-val_size].copy()
            X_val = X_train_val.iloc[-val_size:].copy()
            y_val = y_train_val.iloc[-val_size:].copy()
        else:
            X_train = X_train_val
            y_train = y_train_val
            X_val = None
            y_val = None
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)
        
        print(f"   Time series split:")
        print(f"   Train: {len(X_train)} samples")
        if X_val is not None:
            print(f"   Val: {len(X_val)} samples")
        print(f"   Test: {len(X_test)} samples")
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'X_train_val': X_train_val,
            'y_train_val': y_train_val,
            'cv_splitter': tscv,
            'split_type': 'time_series'
        }
    
    def _cross_sectional_split(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        problem_type: str
    ) -> Dict:
        """
        Cross-sectional split for classification/regression.
        
        Classification: Stratified sampling
        Regression: Random sampling
        """
        is_classification = 'classification' in problem_type
        
        # Determine stratification
        stratify = y if is_classification else None
        
        # Handle edge case where stratification might fail
        if is_classification:
            value_counts = y.value_counts()
            if value_counts.min() < 2:
                print("   ⚠️ Some classes have < 2 samples, disabling stratification")
                stratify = None
        
        # First split: separate test set
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify
        )
        
        # Calculate validation proportion relative to remaining data
        val_fraction = self.val_size / (1 - self.test_size)
        
        # Stratify remaining data for second split
        stratify_train = y_train_val if is_classification else None
        if is_classification and stratify_train is not None:
            value_counts = y_train_val.value_counts()
            if value_counts.min() < 2:
                stratify_train = None
        
        # Second split: train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_fraction,
            random_state=self.random_state,
            stratify=stratify_train
        )
        
        # CV splitter
        if is_classification:
            cv = StratifiedKFold(
                n_splits=self.n_cv_splits,
                shuffle=True,
                random_state=self.random_state
            )
        else:
            cv = KFold(
                n_splits=self.n_cv_splits,
                shuffle=True,
                random_state=self.random_state
            )
        
        split_type = 'stratified' if is_classification else 'random'
        print(f"   {split_type.capitalize()} split:")
        print(f"   Train: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"   Val: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
        print(f"   Test: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        if is_classification:
            print(f"   Class distribution preserved across splits")
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'X_train_val': X_train_val,
            'y_train_val': y_train_val,
            'cv_splitter': cv,
            'split_type': split_type
        }
    
    def get_cv_indices(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        problem_type: str
    ):
        """
        Get cross-validation fold indices.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            problem_type: Problem type
            
        Yields:
            (train_idx, val_idx) tuples
        """
        if problem_type == 'time_series_regression':
            cv = TimeSeriesSplit(n_splits=self.n_cv_splits)
        elif 'classification' in problem_type:
            cv = StratifiedKFold(
                n_splits=self.n_cv_splits,
                shuffle=True,
                random_state=self.random_state
            )
        else:
            cv = KFold(
                n_splits=self.n_cv_splits,
                shuffle=True,
                random_state=self.random_state
            )
        
        for train_idx, val_idx in cv.split(X, y):
            yield train_idx, val_idx
