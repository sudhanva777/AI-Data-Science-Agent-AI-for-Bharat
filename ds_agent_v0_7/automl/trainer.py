"""
AI Data Science Employee v0.7 - Two-Stage Trainer

Two-stage model training:
- Stage 1: Quick baseline with default parameters (3-fold CV)
- Stage 2: Smart tuning with Optuna for top models
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from sklearn.model_selection import cross_val_score
from sklearn.base import clone
import warnings

warnings.filterwarnings('ignore')

from ds_agent_v0_7.automl.model_pool import ModelPoolManager


class TwoStageTrainer:
    """
    Two-stage model training with baseline and Optuna tuning.
    
    Stage 1: Train all models with default parameters
    Stage 2: Tune top N models with Bayesian optimization
    """
    
    def __init__(
        self, 
        model_pool: ModelPoolManager, 
        problem_type: str
    ):
        """
        Initialize the trainer.
        
        Args:
            model_pool: ModelPoolManager instance
            problem_type: Type of ML problem
        """
        self.model_pool = model_pool
        self.problem_type = problem_type
        self.results = {}
        self.trained_models = {}
    
    def stage1_baseline(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        cv: int = 3
    ) -> Dict:
        """
        Train all models with default parameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds
            
        Returns:
            Results dictionary with scores and times
        """
        scoring = self._get_scoring_metric()
        priority_order = self.model_pool.get_priority_order()
        
        print("\n" + "=" * 60)
        print("STAGE 1: Quick Baseline Training")
        print("=" * 60)
        print(f"Models: {len(priority_order)}")
        print(f"CV Folds: {cv}")
        print(f"Scoring: {scoring}")
        
        # Handle NaN and inf values - select only numeric columns
        X_train_clean = X_train.copy()
        numeric_cols = X_train_clean.select_dtypes(include=[np.number]).columns
        X_train_clean[numeric_cols] = X_train_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_train_clean[numeric_cols] = X_train_clean[numeric_cols].fillna(X_train_clean[numeric_cols].median())
        X_train_clean = X_train_clean.select_dtypes(include=[np.number])
        
        for model_name in priority_order:
            print(f"\n📊 Training {model_name}...")
            model = clone(self.model_pool.get_model(model_name))
            
            try:
                start_time = time.time()
                
                scores = cross_val_score(
                    model, X_train_clean, y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1
                )
                
                elapsed_time = time.time() - start_time
                
                self.results[model_name] = {
                    'mean_score': float(scores.mean()),
                    'std_score': float(scores.std()),
                    'training_time': float(elapsed_time),
                    'stage': 'baseline',
                    'cv_folds': cv
                }
                
                print(f"   Score: {scores.mean():.4f} (±{scores.std():.4f})")
                print(f"   Time: {elapsed_time:.2f}s")
                
            except Exception as e:
                print(f"   ⚠️ Failed: {e}")
                self.results[model_name] = {
                    'mean_score': 0,
                    'std_score': 0,
                    'training_time': 0,
                    'stage': 'baseline',
                    'error': str(e)
                }
        
        print("\n" + "-" * 60)
        print("Stage 1 Summary:")
        self._print_leaderboard()
        
        return self.results
    
    def stage2_smart_tuning(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        top_n: int = 3, 
        n_trials: int = 50
    ) -> Dict:
        """
        Tune top N models using Bayesian optimization (Optuna).
        
        Args:
            X_train: Training features
            y_train: Training target
            top_n: Number of top models to tune
            n_trials: Number of Optuna trials per model
            
        Returns:
            Tuned results dictionary
        """
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            print("⚠️ Optuna not installed. Skipping Stage 2.")
            return {}
        
        # Get top models from Stage 1
        sorted_models = sorted(
            [(name, res) for name, res in self.results.items() if 'error' not in res],
            key=lambda x: x[1]['mean_score'],
            reverse=True
        )
        
        top_models = [name for name, _ in sorted_models[:top_n]]
        
        print("\n" + "=" * 60)
        print(f"STAGE 2: Smart Tuning (Top {top_n} Models)")
        print("=" * 60)
        print(f"Selected: {', '.join(top_models)}")
        print(f"Trials per model: {n_trials}")
        
        # Handle NaN and inf values - select only numeric columns
        X_train_clean = X_train.copy()
        numeric_cols = X_train_clean.select_dtypes(include=[np.number]).columns
        X_train_clean[numeric_cols] = X_train_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_train_clean[numeric_cols] = X_train_clean[numeric_cols].fillna(X_train_clean[numeric_cols].median())
        X_train_clean = X_train_clean.select_dtypes(include=[np.number])
        
        tuned_results = {}
        
        for model_name in top_models:
            print(f"\n🔧 Tuning {model_name}...")
            
            try:
                start_time = time.time()
                
                study = optuna.create_study(direction='maximize')
                
                def objective(trial):
                    params = self._suggest_hyperparameters(model_name, trial)
                    model = self._create_model_with_params(model_name, params)
                    
                    if model is None:
                        return 0
                    
                    score = cross_val_score(
                        model, X_train_clean, y_train,
                        cv=3,
                        scoring=self._get_scoring_metric(),
                        n_jobs=-1
                    ).mean()
                    
                    return score
                
                study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
                
                elapsed_time = time.time() - start_time
                
                tuned_results[model_name] = {
                    'best_score': float(study.best_value),
                    'best_params': study.best_params,
                    'n_trials': n_trials,
                    'tuning_time': float(elapsed_time),
                    'stage': 'tuned'
                }
                
                print(f"   Best score: {study.best_value:.4f}")
                print(f"   Time: {elapsed_time:.2f}s")
                
                # Update main results
                self.results[model_name].update({
                    'tuned_score': float(study.best_value),
                    'best_params': study.best_params,
                    'stage': 'tuned'
                })
                
            except Exception as e:
                print(f"   ⚠️ Tuning failed: {e}")
                tuned_results[model_name] = {'error': str(e)}
        
        return tuned_results
    
    def train_final_models(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series
    ) -> Dict[str, Any]:
        """
        Train final models on full training data with best parameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Dictionary of model_name -> trained model
        """
        print("\n" + "=" * 60)
        print("Training Final Models")
        print("=" * 60)
        
        # Handle NaN and inf values - select only numeric columns
        X_train_clean = X_train.copy()
        numeric_cols = X_train_clean.select_dtypes(include=[np.number]).columns
        X_train_clean[numeric_cols] = X_train_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_train_clean[numeric_cols] = X_train_clean[numeric_cols].fillna(X_train_clean[numeric_cols].median())
        X_train_clean = X_train_clean.select_dtypes(include=[np.number])
        
        for model_name, result in self.results.items():
            if 'error' in result:
                continue
            
            print(f"\n📦 Fitting {model_name}...")
            
            try:
                # Use tuned params if available
                if 'best_params' in result:
                    model = self._create_model_with_params(model_name, result['best_params'])
                else:
                    model = clone(self.model_pool.get_model(model_name))
                
                if model is None:
                    continue
                
                model.fit(X_train_clean, y_train)
                self.trained_models[model_name] = model
                print(f"   ✓ Trained successfully")
                
            except Exception as e:
                print(f"   ⚠️ Failed: {e}")
        
        return self.trained_models
    
    def _get_scoring_metric(self) -> str:
        """Get appropriate sklearn scoring metric."""
        if self.problem_type == 'binary_classification':
            return 'roc_auc'
        elif self.problem_type == 'multiclass_classification':
            return 'f1_macro'
        else:  # regression
            return 'neg_root_mean_squared_error'
    
    def _suggest_hyperparameters(self, model_name: str, trial) -> Dict:
        """Define Optuna search spaces for each model."""
        
        if model_name == 'XGBoost':
            return {
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0)
            }
        
        elif model_name == 'LightGBM':
            return {
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0)
            }
        
        elif model_name == 'CatBoost':
            return {
                'depth': trial.suggest_int('depth', 4, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'iterations': trial.suggest_int('iterations', 50, 300),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10)
            }
        
        elif model_name == 'RandomForest':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 30),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10)
            }
        
        elif model_name == 'GradientBoosting':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0)
            }
        
        elif model_name == 'Ridge':
            return {
                'alpha': trial.suggest_float('alpha', 0.001, 100, log=True)
            }
        
        elif model_name == 'LogisticRegression':
            return {
                'C': trial.suggest_float('C', 0.001, 100, log=True),
                'solver': trial.suggest_categorical('solver', ['lbfgs', 'saga'])
            }
        
        return {}
    
    def _create_model_with_params(self, model_name: str, params: Dict) -> Any:
        """Create model instance with specific parameters."""
        
        if model_name == 'XGBoost':
            try:
                if 'classification' in self.problem_type:
                    from xgboost import XGBClassifier
                    return XGBClassifier(
                        **params, 
                        random_state=42,
                        use_label_encoder=False, 
                        eval_metric='logloss',
                        verbosity=0
                    )
                else:
                    from xgboost import XGBRegressor
                    return XGBRegressor(**params, random_state=42, verbosity=0)
            except ImportError:
                return None
        
        elif model_name == 'LightGBM':
            try:
                if 'classification' in self.problem_type:
                    from lightgbm import LGBMClassifier
                    return LGBMClassifier(**params, random_state=42, verbose=-1)
                else:
                    from lightgbm import LGBMRegressor
                    return LGBMRegressor(**params, random_state=42, verbose=-1)
            except ImportError:
                return None
        
        elif model_name == 'CatBoost':
            try:
                if 'classification' in self.problem_type:
                    from catboost import CatBoostClassifier
                    return CatBoostClassifier(**params, random_state=42, verbose=0)
                else:
                    from catboost import CatBoostRegressor
                    return CatBoostRegressor(**params, random_state=42, verbose=0)
            except ImportError:
                return None
        
        elif model_name == 'RandomForest':
            if 'classification' in self.problem_type:
                from sklearn.ensemble import RandomForestClassifier
                return RandomForestClassifier(**params, random_state=42, n_jobs=-1)
            else:
                from sklearn.ensemble import RandomForestRegressor
                return RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        
        elif model_name == 'GradientBoosting':
            if 'classification' in self.problem_type:
                from sklearn.ensemble import GradientBoostingClassifier
                return GradientBoostingClassifier(**params, random_state=42)
            else:
                from sklearn.ensemble import GradientBoostingRegressor
                return GradientBoostingRegressor(**params, random_state=42)
        
        elif model_name == 'Ridge':
            from sklearn.linear_model import Ridge
            return Ridge(**params, random_state=42)
        
        elif model_name == 'LogisticRegression':
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(**params, max_iter=1000, random_state=42, n_jobs=-1)
        
        elif model_name == 'LinearRegression':
            from sklearn.linear_model import LinearRegression
            return LinearRegression(n_jobs=-1)
        
        return None
    
    def _print_leaderboard(self):
        """Print sorted leaderboard of model scores."""
        sorted_results = sorted(
            [(name, res) for name, res in self.results.items() if 'error' not in res],
            key=lambda x: x[1]['mean_score'],
            reverse=True
        )
        
        print("\n🏆 Leaderboard:")
        for i, (name, res) in enumerate(sorted_results, 1):
            print(f"   {i}. {name}: {res['mean_score']:.4f}")
    
    def get_best_model_name(self) -> str:
        """Get name of best performing model."""
        valid_results = [(name, res) for name, res in self.results.items() if 'error' not in res]
        if not valid_results:
            return None
        
        # Prefer tuned score if available
        def get_score(item):
            res = item[1]
            return res.get('tuned_score', res.get('mean_score', 0))
        
        best = max(valid_results, key=get_score)
        return best[0]
