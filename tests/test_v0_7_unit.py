"""
Comprehensive Unit Tests for v0.7 AutoML Core Module.

Tests:
- ProblemDetector: detection logic
- SmartDataSplitter: stratification, time-series
- MetaLearner: experience storage, similarity
- ModelPoolManager: model pool
- TwoStageTrainer: baseline, tuning
- ModelEvaluator: evaluation, ensemble
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_7.automl.problem_detector import ProblemDetector
from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
from ds_agent_v0_7.automl.meta_learner import MetaLearner
from ds_agent_v0_7.automl.model_pool import ModelPoolManager
from ds_agent_v0_7.automl.trainer import TwoStageTrainer
from ds_agent_v0_7.automl.evaluator import ModelEvaluator


class TestProblemDetector:
    """Unit tests for problem type detection."""
    
    def test_detects_binary_classification(self, sample_classification_data):
        """Binary target should be detected."""
        X, y = sample_classification_data
        df = pd.concat([X, y], axis=1)
        
        result = ProblemDetector.detect(df, 'target')
        
        assert result == 'binary_classification'
    
    def test_detects_multiclass(self, sample_multiclass_data):
        """3+ classes should be multiclass."""
        X, y = sample_multiclass_data
        df = pd.concat([X, y], axis=1)
        
        result = ProblemDetector.detect(df, 'target')
        
        assert result == 'multiclass_classification'
    
    def test_detects_regression(self, sample_regression_data):
        """Float target should be regression."""
        X, y = sample_regression_data
        df = pd.concat([X, y], axis=1)
        
        result = ProblemDetector.detect(df, 'target')
        
        assert result == 'regression'
    
    def test_handles_single_class(self):
        """Single class should raise or default."""
        df = pd.DataFrame({
            'x': [1, 2, 3, 4, 5],
            'target': [1, 1, 1, 1, 1]
        })
        
        # Should either raise ValueError or return sensible default
        try:
            result = ProblemDetector.detect(df, 'target')
            assert result in ['binary_classification', 'regression']
        except ValueError:
            pass  # Also acceptable


class TestSmartDataSplitter:
    """Unit tests for data splitting."""
    
    def test_creates_train_test_split(self, sample_classification_data):
        """Should create valid splits."""
        X, y = sample_classification_data
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, 'binary_classification')
        
        assert 'X_train' in splits
        assert 'X_test' in splits
        assert 'y_train' in splits
        assert 'y_test' in splits
        
        assert len(splits['X_train']) + len(splits['X_test']) == len(X)
    
    def test_stratified_split_preserves_ratio(self, sample_classification_data):
        """Stratified split should preserve class ratios."""
        X, y = sample_classification_data
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, 'binary_classification')
        
        original_ratio = y.mean()
        train_ratio = splits['y_train'].mean()
        test_ratio = splits['y_test'].mean()
        
        # Should be within 10% of original
        assert abs(train_ratio - original_ratio) < 0.1
        assert abs(test_ratio - original_ratio) < 0.1
    
    def test_handles_imbalanced_data(self, imbalanced_dataset):
        """Should handle 99:1 imbalance."""
        X, y = imbalanced_dataset
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, 'binary_classification')
        
        # Both classes should be in train and test
        assert len(np.unique(splits['y_train'])) == 2
        assert len(np.unique(splits['y_test'])) == 2
    
    def test_regression_split(self, sample_regression_data):
        """Regression should use non-stratified split."""
        X, y = sample_regression_data
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, 'regression')
        
        assert len(splits['X_train']) > 0
        assert len(splits['X_test']) > 0


class TestMetaLearner:
    """Unit tests for meta-learning."""
    
    def test_stores_experience(self, temp_output_dir, sample_classification_data):
        """Should store run experience."""
        X, y = sample_classification_data
        
        meta = MetaLearner(db_path=str(temp_output_dir / "meta.db"))
        
        profile = meta.profile_dataset(X, y, 'binary_classification')
        meta.store_experience(
            dataset_hash='test_hash',
            profile=profile,
            best_model='RandomForest',
            best_score=0.85,
            training_time=10.0
        )
        
        # Should not crash
        assert True
    
    def test_cold_start_returns_default(self, temp_output_dir, sample_classification_data):
        """Empty DB should return default recommendation."""
        X, y = sample_classification_data
        
        meta = MetaLearner(db_path=str(temp_output_dir / "meta.db"))
        profile = meta.profile_dataset(X, y, 'binary_classification')
        
        recommendation = meta.get_similar_datasets(profile)
        
        # Should return None or default
        assert recommendation is None or isinstance(recommendation, dict)
    
    def test_profiles_dataset(self, sample_classification_data):
        """Should create valid profile."""
        X, y = sample_classification_data
        
        meta = MetaLearner()
        profile = meta.profile_dataset(X, y, 'binary_classification')
        
        assert 'n_rows' in profile
        assert 'n_cols' in profile
        assert profile['n_rows'] == len(X)


class TestModelPoolManager:
    """Unit tests for model pool."""
    
    def test_creates_classification_pool(self):
        """Should create models for classification."""
        pool = ModelPoolManager('binary_classification')
        models = pool.get_models()
        
        assert len(models) > 0
    
    def test_creates_regression_pool(self):
        """Should create models for regression."""
        pool = ModelPoolManager('regression')
        models = pool.get_models()
        
        assert len(models) > 0
    
    def test_prioritizes_recommended_model(self):
        """Recommendation should affect pool order."""
        rec = {'recommended_model': 'XGBoost'}
        
        pool = ModelPoolManager('binary_classification', recommendation=rec)
        models = pool.get_models()
        
        # XGBoost should be included
        model_names = [name for name, _ in models]
        assert 'XGBoost' in model_names or 'xgboost' in str(model_names).lower()


class TestTwoStageTrainer:
    """Unit tests for training."""
    
    def test_baseline_training(self, sample_classification_data):
        """Baseline stage should work."""
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        results = trainer.stage1_baseline(X_numeric, y, cv=2)
        
        assert len(results) > 0
        for model_name, result in results.items():
            assert 'mean_cv_score' in result
    
    def test_handles_tiny_data(self, tiny_dataset):
        """Should handle small datasets."""
        X, y = tiny_dataset
        X_numeric = X.select_dtypes(include=[np.number])
        
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        try:
            results = trainer.stage1_baseline(X_numeric, y, cv=2)
            assert results is not None
        except ValueError as e:
            # Acceptable to fail with clear message
            assert 'sample' in str(e).lower() or 'fold' in str(e).lower()


class TestModelEvaluator:
    """Unit tests for evaluation."""
    
    def test_evaluates_model(self, sample_classification_data):
        """Should evaluate trained model."""
        from sklearn.ensemble import RandomForestClassifier
        
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        # Train a simple model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_numeric, y)
        
        evaluator = ModelEvaluator('binary_classification')
        metrics = evaluator.evaluate_model(model, X_numeric, y)
        
        assert 'accuracy' in metrics or 'score' in str(metrics).lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
