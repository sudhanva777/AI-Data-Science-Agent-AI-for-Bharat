"""
AI Data Science Employee v0.7 - Model Evaluator

Evaluate trained models and select best:
- Problem-specific metrics
- Ensemble creation for close-scoring models
- Comprehensive evaluation report
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from scipy.stats import mode as scipy_mode
import warnings

warnings.filterwarnings('ignore')


class VotingEnsemble:
    """
    Simple voting/averaging ensemble for multiple models.
    """
    
    def __init__(self, models: List[Any], problem_type: str, model_names: List[str] = None):
        """
        Initialize ensemble.
        
        Args:
            models: List of trained model instances
            problem_type: Type of ML problem
            model_names: Names of models in ensemble
        """
        self.models = models
        self.problem_type = problem_type
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make ensemble predictions.
        
        Classification: Majority vote
        Regression: Average
        """
        # Handle NaN and inf - select only numeric columns
        X_clean = X.copy()
        numeric_cols = X_clean.select_dtypes(include=[np.number]).columns
        X_clean[numeric_cols] = X_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_clean[numeric_cols] = X_clean[numeric_cols].fillna(X_clean[numeric_cols].median())
        X_clean = X_clean.select_dtypes(include=[np.number])
        
        predictions = np.array([model.predict(X_clean) for model in self.models])
        
        if 'classification' in self.problem_type:
            # Majority vote
            result = scipy_mode(predictions, axis=0, keepdims=False)
            return result.mode.flatten()
        else:
            # Average
            return predictions.mean(axis=0)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get ensemble probability predictions (classification only).
        """
        if 'classification' not in self.problem_type:
            raise ValueError("predict_proba only available for classification")
        
        # Handle NaN and inf - select only numeric columns
        X_clean = X.copy()
        numeric_cols = X_clean.select_dtypes(include=[np.number]).columns
        X_clean[numeric_cols] = X_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_clean[numeric_cols] = X_clean[numeric_cols].fillna(X_clean[numeric_cols].median())
        X_clean = X_clean.select_dtypes(include=[np.number])
        
        probas = []
        for model in self.models:
            if hasattr(model, 'predict_proba'):
                probas.append(model.predict_proba(X_clean))
        
        if not probas:
            raise ValueError("No models support predict_proba")
        
        return np.mean(probas, axis=0)


class ModelEvaluator:
    """
    Evaluate trained models and select the best one.
    
    Considers:
    - Primary and secondary metrics
    - Close-scoring models for potential ensembling
    - Comprehensive evaluation report generation
    """
    
    def __init__(self, problem_type: str):
        """
        Initialize evaluator.
        
        Args:
            problem_type: Type of ML problem
        """
        self.problem_type = problem_type
    
    def evaluate_on_test(
        self, 
        models: Dict[str, Any], 
        X_test: pd.DataFrame, 
        y_test: pd.Series
    ) -> Dict:
        """
        Evaluate all models on hold-out test set.
        
        Args:
            models: Dictionary of model_name -> trained model
            X_test: Test features
            y_test: Test target
            
        Returns:
            Evaluation results for each model
        """
        from sklearn.metrics import (
            roc_auc_score, f1_score, accuracy_score, precision_score, recall_score,
            mean_squared_error, mean_absolute_error, r2_score
        )
        
        print("\n" + "=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)
        
        # Handle NaN and inf - select only numeric columns
        X_test_clean = X_test.copy()
        numeric_cols = X_test_clean.select_dtypes(include=[np.number]).columns
        X_test_clean[numeric_cols] = X_test_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_test_clean[numeric_cols] = X_test_clean[numeric_cols].fillna(X_test_clean[numeric_cols].median())
        X_test_clean = X_test_clean.select_dtypes(include=[np.number])
        
        results = {}
        
        for model_name, model in models.items():
            print(f"\n📊 Evaluating {model_name}...")
            
            try:
                y_pred = model.predict(X_test_clean)
                
                if 'classification' in self.problem_type:
                    results[model_name] = {
                        'accuracy': float(accuracy_score(y_test, y_pred)),
                        'f1_score': float(f1_score(y_test, y_pred, average='macro'))
                    }
                    
                    # Precision and Recall
                    results[model_name]['precision'] = float(
                        precision_score(y_test, y_pred, average='macro', zero_division=0)
                    )
                    results[model_name]['recall'] = float(
                        recall_score(y_test, y_pred, average='macro', zero_division=0)
                    )
                    
                    # ROC-AUC for binary classification
                    if self.problem_type == 'binary_classification':
                        if hasattr(model, 'predict_proba'):
                            y_proba = model.predict_proba(X_test_clean)[:, 1]
                            results[model_name]['roc_auc'] = float(roc_auc_score(y_test, y_proba))
                    
                    print(f"   Accuracy: {results[model_name]['accuracy']:.4f}")
                    print(f"   F1 Score: {results[model_name]['f1_score']:.4f}")
                    if 'roc_auc' in results[model_name]:
                        print(f"   ROC-AUC: {results[model_name]['roc_auc']:.4f}")
                
                else:  # regression
                    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
                    mae = float(mean_absolute_error(y_test, y_pred))
                    r2 = float(r2_score(y_test, y_pred))
                    
                    results[model_name] = {
                        'rmse': rmse,
                        'mae': mae,
                        'r2': r2
                    }
                    
                    # MAPE (handle zeros)
                    mask = y_test != 0
                    if mask.sum() > 0:
                        mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100)
                        results[model_name]['mape'] = mape
                    
                    print(f"   RMSE: {rmse:.4f}")
                    print(f"   MAE: {mae:.4f}")
                    print(f"   R²: {r2:.4f}")
                    
            except Exception as e:
                print(f"   ⚠️ Evaluation failed: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def select_best_model(
        self, 
        results: Dict, 
        models: Dict[str, Any],
        ensemble_threshold: float = 0.01
    ) -> Dict:
        """
        Select best model or create ensemble if scores are close.
        
        Args:
            results: Evaluation results dictionary
            models: Dictionary of trained models
            ensemble_threshold: Threshold for considering ensemble
            
        Returns:
            Selection dictionary with final model
        """
        # Filter out models with errors
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if not valid_results:
            raise ValueError("No valid model results found")
        
        # Determine primary metric and direction
        if self.problem_type == 'binary_classification':
            metric = 'roc_auc' if 'roc_auc' in list(valid_results.values())[0] else 'f1_score'
            maximize = True
        elif self.problem_type == 'multiclass_classification':
            metric = 'f1_score'
            maximize = True
        else:  # regression
            metric = 'rmse'
            maximize = False
        
        # Sort by metric
        def get_metric(item):
            return item[1].get(metric, 0 if maximize else float('inf'))
        
        sorted_models = sorted(
            valid_results.items(),
            key=get_metric,
            reverse=maximize
        )
        
        best_name, best_metrics = sorted_models[0]
        
        print("\n" + "-" * 60)
        print(f"Best model: {best_name}")
        print(f"Primary metric ({metric}): {best_metrics[metric]:.4f}")
        
        # Check if ensembling could help
        if len(sorted_models) > 1:
            second_name, second_metrics = sorted_models[1]
            diff = abs(best_metrics[metric] - second_metrics[metric])
            
            if diff < ensemble_threshold:
                print(f"\n🔀 Top 2 models within {ensemble_threshold} threshold")
                print(f"   Creating ensemble of {best_name} and {second_name}")
                
                ensemble_model = VotingEnsemble(
                    models=[models[best_name], models[second_name]],
                    problem_type=self.problem_type,
                    model_names=[best_name, second_name]
                )
                
                return {
                    'type': 'ensemble',
                    'model_names': [best_name, second_name],
                    'final_model': ensemble_model,
                    'metrics': best_metrics,
                    'primary_metric': metric
                }
        
        return {
            'type': 'single',
            'model_name': best_name,
            'final_model': models[best_name],
            'metrics': best_metrics,
            'primary_metric': metric
        }
    
    def generate_report(
        self, 
        results: Dict, 
        selection: Dict,
        training_results: Dict = None
    ) -> Dict:
        """
        Generate comprehensive evaluation report.
        
        Args:
            results: Test set evaluation results
            selection: Model selection results
            training_results: Optional training results from trainer
            
        Returns:
            Complete evaluation report dictionary
        """
        report = {
            'problem_type': self.problem_type,
            'model_evaluation': results,
            'selected_model': {
                'type': selection['type'],
                'name': selection.get('model_name') or selection.get('model_names'),
                'metrics': selection['metrics'],
                'primary_metric': selection['primary_metric']
            },
            'leaderboard': self._create_leaderboard(results)
        }
        
        if training_results:
            report['training_summary'] = {
                name: {
                    'cv_score': res.get('mean_score'),
                    'tuned_score': res.get('tuned_score'),
                    'training_time': res.get('training_time'),
                    'best_params': res.get('best_params')
                }
                for name, res in training_results.items()
                if 'error' not in res
            }
        
        return report
    
    def _create_leaderboard(self, results: Dict) -> List[Dict]:
        """Create sorted leaderboard from results."""
        # Determine metric and direction
        if self.problem_type == 'binary_classification':
            metric = 'roc_auc' if 'roc_auc' in list(results.values())[0] else 'f1_score'
            maximize = True
        elif self.problem_type == 'multiclass_classification':
            metric = 'f1_score'
            maximize = True
        else:
            metric = 'rmse'
            maximize = False
        
        valid = [(k, v) for k, v in results.items() if 'error' not in v]
        sorted_results = sorted(
            valid,
            key=lambda x: x[1].get(metric, 0 if maximize else float('inf')),
            reverse=maximize
        )
        
        return [
            {'rank': i+1, 'model': name, 'score': res.get(metric), 'metric': metric}
            for i, (name, res) in enumerate(sorted_results)
        ]
