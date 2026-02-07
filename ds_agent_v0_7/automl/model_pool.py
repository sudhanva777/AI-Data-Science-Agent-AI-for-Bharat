"""
AI Data Science Employee v0.7 - Model Pool Manager

Curated model pools for each problem type:
- Classification: LogisticRegression, RandomForest, GradientBoosting, XGBoost, LightGBM, CatBoost
- Regression: Linear, Ridge, RandomForest, GradientBoosting, XGBoost, LightGBM, CatBoost
- Priority ordering based on meta-learner recommendations
"""

import numpy as np
from typing import Dict, List, Optional, Any
import warnings

warnings.filterwarnings('ignore')


class ModelPoolManager:
    """
    Curated model pool based on problem type and meta-learning.
    
    Focus on proven Kaggle-winning algorithms, not every possible model.
    Models are ordered by priority (meta-recommended first).
    """
    
    def __init__(
        self, 
        problem_type: str, 
        meta_recommendation: Optional[Dict] = None
    ):
        """
        Initialize the model pool.
        
        Args:
            problem_type: Type of ML problem
            meta_recommendation: Optional recommendation from MetaLearner
        """
        self.problem_type = problem_type
        self.meta_recommendation = meta_recommendation
        self.models = self._get_model_pool()
    
    def _get_model_pool(self) -> Dict:
        """
        Return curated models for the problem type.
        
        Returns:
            Dictionary of model_name -> model instance
        """
        if 'classification' in self.problem_type:
            return self._get_classification_pool()
        elif self.problem_type in ['regression', 'time_series_regression']:
            return self._get_regression_pool()
        else:
            # Default to regression
            return self._get_regression_pool()
    
    def _get_classification_pool(self) -> Dict:
        """Get classification model pool."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        
        pool = {
            'LogisticRegression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                n_jobs=-1
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100, 
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            )
        }
        
        # Try to add XGBoost
        try:
            from xgboost import XGBClassifier
            pool['XGBoost'] = XGBClassifier(
                n_estimators=100, 
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss',
                verbosity=0
            )
        except ImportError:
            pass
        
        # Try to add LightGBM
        try:
            from lightgbm import LGBMClassifier
            pool['LightGBM'] = LGBMClassifier(
                n_estimators=100, 
                random_state=42,
                verbose=-1
            )
        except ImportError:
            pass
        
        # Try to add CatBoost
        try:
            from catboost import CatBoostClassifier
            pool['CatBoost'] = CatBoostClassifier(
                iterations=100, 
                random_state=42,
                verbose=0
            )
        except ImportError:
            pass
        
        return pool
    
    def _get_regression_pool(self) -> Dict:
        """Get regression model pool."""
        from sklearn.linear_model import LinearRegression, Ridge
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        
        pool = {
            'LinearRegression': LinearRegression(n_jobs=-1),
            'Ridge': Ridge(random_state=42),
            'RandomForest': RandomForestRegressor(
                n_estimators=100, 
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingRegressor(
                n_estimators=100,
                random_state=42
            )
        }
        
        # Try to add XGBoost
        try:
            from xgboost import XGBRegressor
            pool['XGBoost'] = XGBRegressor(
                n_estimators=100, 
                random_state=42,
                verbosity=0
            )
        except ImportError:
            pass
        
        # Try to add LightGBM
        try:
            from lightgbm import LGBMRegressor
            pool['LightGBM'] = LGBMRegressor(
                n_estimators=100, 
                random_state=42,
                verbose=-1
            )
        except ImportError:
            pass
        
        # Try to add CatBoost
        try:
            from catboost import CatBoostRegressor
            pool['CatBoost'] = CatBoostRegressor(
                iterations=100, 
                random_state=42,
                verbose=0
            )
        except ImportError:
            pass
        
        return pool
    
    def get_priority_order(self) -> List[str]:
        """
        Return models in priority order.
        
        Meta-recommended model comes first, then others.
        
        Returns:
            List of model names in priority order
        """
        model_names = list(self.models.keys())
        
        if self.meta_recommendation:
            rec_model = self.meta_recommendation.get('recommended_model')
            if rec_model and rec_model in model_names:
                # Move recommended to front
                model_names.remove(rec_model)
                model_names.insert(0, rec_model)
                print(f"   📚 Meta-learner priority: {rec_model} first")
        
        return model_names
    
    def get_model(self, name: str) -> Any:
        """
        Get a specific model by name.
        
        Args:
            name: Model name
            
        Returns:
            Model instance or None
        """
        return self.models.get(name)
    
    def list_models(self) -> List[str]:
        """List all available model names."""
        return list(self.models.keys())
    
    def get_model_count(self) -> int:
        """Get number of models in pool."""
        return len(self.models)
