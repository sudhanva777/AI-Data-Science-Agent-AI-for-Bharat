"""
AI Data Science Employee v0.6 - Three-Stage Feature Selector

Implements three-stage feature selection:
- Stage 1: Filter methods (variance, correlation)
- Stage 2: Embedded methods (RF + XGBoost importance)
- Stage 3: Wrapper methods (RFE for high-dimensional data)
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')


@dataclass
class SelectionLog:
    """Logs all feature selection operations."""
    stage1: Dict = field(default_factory=dict)
    stage2: Dict = field(default_factory=dict)
    stage3: Dict = field(default_factory=dict)
    final_features: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            'stage1_filter': self.stage1,
            'stage2_embedded': self.stage2,
            'stage3_wrapper': self.stage3,
            'final_features': self.final_features,
            'summary': {
                'total_selected': len(self.final_features)
            }
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class ThreeStageFeatureSelector:
    """
    Three-stage feature selection pipeline.
    
    Stage 1: Filter methods (fast elimination)
        - VarianceThreshold: Remove constant/quasi-constant features
        - Correlation filter: Remove highly correlated duplicates
    
    Stage 2: Embedded methods (importance-based)
        - Train RandomForest + XGBoost
        - Keep top 80% by cumulative importance
    
    Stage 3: Wrapper methods (RFE - only if needed)
        - Only runs if > 50 features remain
        - Uses Recursive Feature Elimination
    """
    
    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        problem_type: str,
        variance_threshold: float = 0.01,
        correlation_threshold: float = 0.95,
        importance_threshold: float = 0.80,
        max_features_before_rfe: int = 50,
        rfe_target_features: int = 50
    ):
        """
        Initialize the feature selector.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            problem_type: 'binary_classification', 'multiclass_classification', 
                         'regression', or 'time_series_regression'
            variance_threshold: Min variance to keep feature
            correlation_threshold: Max correlation before removing one feature
            importance_threshold: Cumulative importance threshold for Stage 2
            max_features_before_rfe: Only run RFE if more features than this
            rfe_target_features: Target number of features for RFE
        """
        self.X = X.copy()
        self.y = y.copy()
        self.problem_type = problem_type
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.importance_threshold = importance_threshold
        self.max_features_before_rfe = max_features_before_rfe
        self.rfe_target_features = rfe_target_features
        
        self.log = SelectionLog()
        
    def select_features(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Execute three-stage feature selection.
        
        Returns:
            - Selected features DataFrame
            - Selection log dictionary
        """
        print("\n" + "=" * 60)
        print("v0.6 THREE-STAGE FEATURE SELECTION")
        print("=" * 60)
        print(f"Initial features: {self.X.shape[1]}")
        
        # Stage 1: Filter
        print("\n📌 STAGE 1: Filter Methods")
        print("-" * 40)
        X_filtered = self._stage1_filter(self.X.copy())
        
        # Stage 2: Embedded
        print("\n📌 STAGE 2: Embedded Methods")
        print("-" * 40)
        X_embedded = self._stage2_embedded(X_filtered)
        
        # Stage 3: Wrapper (conditional)
        print("\n📌 STAGE 3: Wrapper Methods")
        print("-" * 40)
        X_final = self._stage3_wrapper(X_embedded)
        
        self.log.final_features = X_final.columns.tolist()
        
        print("\n" + "=" * 60)
        print("FEATURE SELECTION COMPLETE")
        print("=" * 60)
        print(f"Original features: {self.X.shape[1]}")
        print(f"Final features: {X_final.shape[1]}")
        print(f"Reduction: {((self.X.shape[1] - X_final.shape[1]) / self.X.shape[1] * 100):.1f}%")
        
        return X_final, self.log.to_dict()
    
    def _stage1_filter(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Stage 1: Filter methods for fast elimination.
        
        1. Remove constant/quasi-constant features (VarianceThreshold)
        2. Remove highly correlated duplicates
        """
        from sklearn.feature_selection import VarianceThreshold
        
        initial_features = X.shape[1]
        
        # 1. Variance filter - only on numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        variance_removed = []
        if len(numeric_cols) > 0:
            X_numeric = X[numeric_cols].copy()
            
            # Handle any remaining NaN values
            X_numeric = X_numeric.fillna(X_numeric.median())
            
            try:
                selector = VarianceThreshold(threshold=self.variance_threshold)
                selector.fit(X_numeric)
                
                # Get features that passed
                mask = selector.get_support()
                kept_numeric = numeric_cols[mask].tolist()
                variance_removed = numeric_cols[~mask].tolist()
                
                X = X[kept_numeric + non_numeric_cols]
            except Exception as e:
                print(f"   ⚠️ Variance filter skipped: {e}")
        
        print(f"   Variance filter: removed {len(variance_removed)} constant/low-variance features")
        
        # 2. Correlation filter - only on numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        correlation_removed = []
        
        if len(numeric_cols) > 1:
            try:
                corr_matrix = X[numeric_cols].corr().abs()
                
                # Create upper triangle mask
                upper_tri = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
                upper_corr = corr_matrix.where(upper_tri)
                
                # Find features with correlation above threshold
                to_drop = [
                    column for column in upper_corr.columns
                    if any(upper_corr[column] > self.correlation_threshold)
                ]
                
                correlation_removed = to_drop
                X = X.drop(columns=to_drop)
                
            except Exception as e:
                print(f"   ⚠️ Correlation filter skipped: {e}")
        
        print(f"   Correlation filter: removed {len(correlation_removed)} highly correlated features")
        
        # Log
        self.log.stage1 = {
            'method': 'variance + correlation',
            'initial_features': initial_features,
            'variance_threshold': self.variance_threshold,
            'variance_removed': variance_removed,
            'correlation_threshold': self.correlation_threshold,
            'correlation_removed': correlation_removed,
            'remaining_features': X.shape[1]
        }
        
        print(f"   ✓ Stage 1 complete: {X.shape[1]} features remaining")
        return X
    
    def _stage2_embedded(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Stage 2: Embedded methods using model importance.
        
        1. Train RandomForest + XGBoost quickly
        2. Average feature importances
        3. Keep top 80% by cumulative importance
        """
        # Only work with numeric columns for tree models
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) == 0:
            print("   ⚠️ No numeric features for Stage 2")
            self.log.stage2 = {'skipped': True, 'reason': 'no_numeric_features'}
            return X
        
        X_numeric = X[numeric_cols].copy()
        
        # Handle NaN values
        X_numeric = X_numeric.fillna(X_numeric.median())
        
        # Handle infinite values
        X_numeric = X_numeric.replace([np.inf, -np.inf], np.nan)
        X_numeric = X_numeric.fillna(0)
        
        initial_features = X_numeric.shape[1]
        
        try:
            # Import tree models
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            
            try:
                from xgboost import XGBClassifier, XGBRegressor
                has_xgboost = True
            except ImportError:
                has_xgboost = False
                print("   ⚠️ XGBoost not available, using RF only")
            
            # Train models
            if 'classification' in self.problem_type:
                rf = RandomForestClassifier(
                    n_estimators=50, 
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1
                )
                if has_xgboost:
                    xgb = XGBClassifier(
                        n_estimators=50,
                        max_depth=6,
                        random_state=42,
                        use_label_encoder=False,
                        eval_metric='logloss',
                        verbosity=0
                    )
            else:
                rf = RandomForestRegressor(
                    n_estimators=50,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1
                )
                if has_xgboost:
                    xgb = XGBRegressor(
                        n_estimators=50,
                        max_depth=6,
                        random_state=42,
                        verbosity=0
                    )
            
            # Fit models
            rf.fit(X_numeric, self.y)
            
            if has_xgboost:
                xgb.fit(X_numeric, self.y)
                # Average importances
                importances = (rf.feature_importances_ + xgb.feature_importances_) / 2
            else:
                importances = rf.feature_importances_
            
            # Sort by importance
            sorted_idx = np.argsort(importances)[::-1]
            sorted_importances = importances[sorted_idx]
            sorted_features = np.array(numeric_cols)[sorted_idx]
            
            # Cumulative importance
            cumsum = np.cumsum(sorted_importances)
            n_keep = np.argmax(cumsum >= self.importance_threshold) + 1
            n_keep = max(n_keep, 1)  # Keep at least 1 feature
            
            features_to_keep = sorted_features[:n_keep].tolist()
            features_removed = sorted_features[n_keep:].tolist()
            
            # Keep non-numeric columns too
            non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
            final_cols = features_to_keep + non_numeric_cols
            
            X = X[final_cols]
            
            # Log
            self.log.stage2 = {
                'method': 'random_forest_xgboost_importance' if has_xgboost else 'random_forest_importance',
                'initial_features': initial_features,
                'importance_threshold': self.importance_threshold,
                'kept_features': features_to_keep,
                'removed_features': features_removed,
                'feature_importances': dict(zip(
                    sorted_features[:20].tolist(),  # Top 20
                    sorted_importances[:20].tolist()
                )),
                'remaining_features': X.shape[1]
            }
            
            print(f"   Model-based importance: keeping {len(features_to_keep)} of {initial_features} features")
            print(f"   ✓ Stage 2 complete: {X.shape[1]} features remaining")
            
        except Exception as e:
            print(f"   ⚠️ Stage 2 failed: {e}")
            self.log.stage2 = {'error': str(e), 'skipped': True}
        
        return X
    
    def _stage3_wrapper(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Stage 3: Wrapper methods using RFE (only if needed).
        
        Only runs if more than max_features_before_rfe features remain.
        Uses Recursive Feature Elimination with XGBoost.
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) <= self.max_features_before_rfe:
            print(f"   Features ({len(numeric_cols)}) ≤ threshold ({self.max_features_before_rfe})")
            print("   ✓ Stage 3 skipped: already optimal")
            self.log.stage3 = {
                'skipped': True,
                'reason': 'already_optimal',
                'current_features': len(numeric_cols),
                'threshold': self.max_features_before_rfe
            }
            return X
        
        X_numeric = X[numeric_cols].copy()
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Handle NaN and inf values
        X_numeric = X_numeric.fillna(X_numeric.median())
        X_numeric = X_numeric.replace([np.inf, -np.inf], np.nan)
        X_numeric = X_numeric.fillna(0)
        
        try:
            from sklearn.feature_selection import RFE
            
            try:
                from xgboost import XGBClassifier, XGBRegressor
                
                if 'classification' in self.problem_type:
                    estimator = XGBClassifier(
                        n_estimators=50,
                        max_depth=6,
                        random_state=42,
                        use_label_encoder=False,
                        eval_metric='logloss',
                        verbosity=0
                    )
                else:
                    estimator = XGBRegressor(
                        n_estimators=50,
                        max_depth=6,
                        random_state=42,
                        verbosity=0
                    )
            except ImportError:
                from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
                
                if 'classification' in self.problem_type:
                    estimator = RandomForestClassifier(n_estimators=50, random_state=42)
                else:
                    estimator = RandomForestRegressor(n_estimators=50, random_state=42)
            
            # RFE
            n_features_to_select = min(self.rfe_target_features, len(numeric_cols))
            step = max(1, (len(numeric_cols) - n_features_to_select) // 10)
            
            selector = RFE(
                estimator,
                n_features_to_select=n_features_to_select,
                step=step
            )
            selector.fit(X_numeric, self.y)
            
            # Get selected features
            selected_features = np.array(numeric_cols)[selector.support_].tolist()
            eliminated_features = np.array(numeric_cols)[~selector.support_].tolist()
            
            # Combine with non-numeric
            final_cols = selected_features + non_numeric_cols
            X = X[final_cols]
            
            # Log
            self.log.stage3 = {
                'method': 'RFE',
                'initial_features': len(numeric_cols),
                'n_features_to_select': n_features_to_select,
                'final_features': selected_features,
                'eliminated_features': eliminated_features,
                'remaining_features': X.shape[1]
            }
            
            print(f"   RFE: selected {len(selected_features)} of {len(numeric_cols)} features")
            print(f"   ✓ Stage 3 complete: {X.shape[1]} features remaining")
            
        except Exception as e:
            print(f"   ⚠️ Stage 3 failed: {e}")
            self.log.stage3 = {'error': str(e), 'skipped': True}
        
        return X
    
    def get_selection_log(self) -> Dict:
        """Return the feature selection log."""
        return self.log.to_dict()
    
    def save_selection_report(self, output_path: str):
        """Save feature selection report to JSON file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(self.log.to_json())
        print(f"   💾 Saved selection report: {output_path}")
