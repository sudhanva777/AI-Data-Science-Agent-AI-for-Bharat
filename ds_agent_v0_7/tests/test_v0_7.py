"""
Unit tests for AI Data Science Employee v0.7 - AutoML Core
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_7.automl.problem_detector import ProblemDetector
from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
from ds_agent_v0_7.automl.meta_learner import MetaLearner
from ds_agent_v0_7.automl.model_pool import ModelPoolManager
from ds_agent_v0_7.automl.trainer import TwoStageTrainer
from ds_agent_v0_7.automl.evaluator import ModelEvaluator, VotingEnsemble


class TestProblemDetector:
    """Test problem type detection."""
    
    def test_binary_classification(self):
        """Should detect binary classification."""
        df = pd.DataFrame({
            'feature': [1, 2, 3, 4],
            'target': [0, 1, 0, 1]
        })
        
        result = ProblemDetector.detect(df, 'target')
        assert result == 'binary_classification'
    
    def test_multiclass_classification(self):
        """Should detect multiclass classification."""
        df = pd.DataFrame({
            'feature': range(100),
            'target': np.random.choice(['A', 'B', 'C', 'D'], 100)
        })
        
        result = ProblemDetector.detect(df, 'target')
        assert result == 'multiclass_classification'
    
    def test_regression(self):
        """Should detect regression."""
        df = pd.DataFrame({
            'feature': range(100),
            'target': np.random.randn(100)
        })
        
        result = ProblemDetector.detect(df, 'target')
        assert result == 'regression'
    
    def test_time_series_detection(self):
        """Should detect time series from datetime column."""
        df = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=100, freq='D'),
            'target': np.random.randn(100)
        })
        
        result = ProblemDetector.detect(df, 'target')
        assert result == 'time_series_regression'
    
    def test_missing_target_column(self):
        """Should raise error for missing target."""
        df = pd.DataFrame({'feature': [1, 2, 3]})
        
        with pytest.raises(ValueError):
            ProblemDetector.detect(df, 'missing')


class TestSmartDataSplitter:
    """Test data splitting strategies."""
    
    @pytest.fixture
    def classification_data(self):
        np.random.seed(42)
        X = pd.DataFrame({
            'a': np.random.randn(200),
            'b': np.random.randn(200)
        })
        y = pd.Series(np.random.randint(0, 2, 200))
        return X, y
    
    @pytest.fixture
    def regression_data(self):
        np.random.seed(42)
        X = pd.DataFrame({
            'a': np.random.randn(200),
            'b': np.random.randn(200)
        })
        y = pd.Series(np.random.randn(200))
        return X, y
    
    def test_stratified_split(self, classification_data):
        """Classification should use stratified split."""
        X, y = classification_data
        splitter = SmartDataSplitter()
        
        result = splitter.split(X, y, 'binary_classification')
        
        assert 'X_train' in result
        assert 'X_val' in result
        assert 'X_test' in result
        assert result['split_type'] == 'stratified'
    
    def test_random_split(self, regression_data):
        """Regression should use random split."""
        X, y = regression_data
        splitter = SmartDataSplitter()
        
        result = splitter.split(X, y, 'regression')
        
        assert result['split_type'] == 'random'
    
    def test_time_series_split(self):
        """Time series should use chronological split."""
        X = pd.DataFrame({'a': np.random.randn(100)})
        y = pd.Series(np.random.randn(100))
        
        splitter = SmartDataSplitter()
        result = splitter.split(X, y, 'time_series_regression')
        
        assert result['split_type'] == 'time_series'


class TestMetaLearner:
    """Test meta-learning system."""
    
    @pytest.fixture
    def meta_learner(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'test_exp.db'
            yield MetaLearner(db_path=str(db_path))
    
    def test_profile_dataset(self, meta_learner):
        """Should create dataset profile."""
        X = pd.DataFrame({
            'numeric': np.random.randn(100),
            'category': np.random.choice(['A', 'B'], 100)
        })
        y = pd.Series(np.random.randint(0, 2, 100))
        
        profile = meta_learner.profile_dataset(X, y, 'binary_classification')
        
        assert 'n_rows' in profile
        assert 'pct_numeric' in profile
        assert profile['n_rows'] == 100
    
    def test_store_experience(self, meta_learner):
        """Should store experience in database."""
        run_data = {
            'n_rows': 100,
            'n_cols': 5,
            'pct_categorical': 0.2,
            'pct_numeric': 0.8,
            'pct_missing': 0.01,
            'target_cardinality': 2,
            'problem_type': 'binary_classification',
            'best_model': 'XGBoost',
            'best_score': 0.85
        }
        
        meta_learner.store_experience(run_data)
        
        count = meta_learner.get_experience_count()
        assert count == 1
    
    def test_no_similar_datasets(self, meta_learner):
        """Should return None when no experiences."""
        profile = {'n_rows': 100, 'problem_type': 'regression'}
        
        result = meta_learner.get_similar_datasets(profile)
        
        assert result is None


class TestModelPoolManager:
    """Test model pool management."""
    
    def test_classification_pool(self):
        """Should create classification model pool."""
        pool = ModelPoolManager('binary_classification')
        
        assert 'LogisticRegression' in pool.models
        assert 'RandomForest' in pool.models
    
    def test_regression_pool(self):
        """Should create regression model pool."""
        pool = ModelPoolManager('regression')
        
        assert 'LinearRegression' in pool.models
        assert 'Ridge' in pool.models
    
    def test_priority_with_recommendation(self):
        """Should prioritize recommended model."""
        meta_rec = {'recommended_model': 'RandomForest'}
        pool = ModelPoolManager('binary_classification', meta_rec)
        
        priority = pool.get_priority_order()
        
        assert priority[0] == 'RandomForest'


class TestTwoStageTrainer:
    """Test two-stage training."""
    
    @pytest.fixture
    def training_data(self):
        np.random.seed(42)
        X = pd.DataFrame({
            'a': np.random.randn(200),
            'b': np.random.randn(200)
        })
        y = pd.Series(np.random.randint(0, 2, 200))
        return X, y
    
    def test_stage1_baseline(self, training_data):
        """Stage 1 should train all models."""
        X, y = training_data
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        results = trainer.stage1_baseline(X, y, cv=2)
        
        assert len(results) > 0
        assert 'mean_score' in list(results.values())[0]
    
    def test_get_best_model(self, training_data):
        """Should identify best model."""
        X, y = training_data
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        trainer.stage1_baseline(X, y, cv=2)
        best = trainer.get_best_model_name()
        
        assert best is not None


class TestModelEvaluator:
    """Test model evaluation."""
    
    def test_evaluate_classification(self):
        """Should evaluate classification models."""
        from sklearn.linear_model import LogisticRegression
        
        np.random.seed(42)
        X_test = pd.DataFrame({'a': np.random.randn(50)})
        y_test = pd.Series(np.random.randint(0, 2, 50))
        
        model = LogisticRegression()
        model.fit(X_test, y_test)
        
        evaluator = ModelEvaluator('binary_classification')
        results = evaluator.evaluate_on_test({'LR': model}, X_test, y_test)
        
        assert 'LR' in results
        assert 'accuracy' in results['LR']
    
    def test_evaluate_regression(self):
        """Should evaluate regression models."""
        from sklearn.linear_model import LinearRegression
        
        np.random.seed(42)
        X_test = pd.DataFrame({'a': np.random.randn(50)})
        y_test = pd.Series(np.random.randn(50))
        
        model = LinearRegression()
        model.fit(X_test, y_test)
        
        evaluator = ModelEvaluator('regression')
        results = evaluator.evaluate_on_test({'LR': model}, X_test, y_test)
        
        assert 'rmse' in results['LR']
        assert 'r2' in results['LR']


class TestVotingEnsemble:
    """Test ensemble creation."""
    
    def test_classification_ensemble(self):
        """Should create classification ensemble."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        np.random.seed(42)
        X = pd.DataFrame({'a': np.random.randn(100)})
        y = pd.Series(np.random.randint(0, 2, 100))
        
        m1 = LogisticRegression().fit(X, y)
        m2 = RandomForestClassifier(n_estimators=10).fit(X, y)
        
        ensemble = VotingEnsemble([m1, m2], 'binary_classification')
        predictions = ensemble.predict(X)
        
        assert len(predictions) == 100


class TestIntegration:
    """Integration tests for v0.7 pipeline."""
    
    def test_full_v07_pipeline(self):
        """Run full v0.7 AutoML pipeline."""
        np.random.seed(42)
        
        # Create data
        n = 200
        X = pd.DataFrame({
            'a': np.random.randn(n),
            'b': np.random.randn(n),
            'c': np.random.randn(n)
        })
        y = pd.Series((X['a'] + X['b'] > 0).astype(int))
        
        # Problem detection
        df_full = pd.concat([X, y.rename('target')], axis=1)
        problem_type = ProblemDetector.detect(df_full, 'target')
        assert problem_type == 'binary_classification'
        
        # Data splitting
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, problem_type)
        
        # Model pool
        pool = ModelPoolManager(problem_type)
        
        # Training
        trainer = TwoStageTrainer(pool, problem_type)
        trainer.stage1_baseline(splits['X_train'], splits['y_train'], cv=2)
        
        # Train final models
        final_models = trainer.train_final_models(splits['X_train'], splits['y_train'])
        
        # Evaluation
        evaluator = ModelEvaluator(problem_type)
        results = evaluator.evaluate_on_test(final_models, splits['X_test'], splits['y_test'])
        
        # Selection
        selection = evaluator.select_best_model(results, final_models)
        
        assert selection['final_model'] is not None
        assert 'metrics' in selection


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
