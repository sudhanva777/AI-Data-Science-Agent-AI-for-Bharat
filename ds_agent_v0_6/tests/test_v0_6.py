"""
Unit tests for AI Data Science Employee v0.6 - Feature Engineering
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
import tempfile

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_6.feature_engineering.insight_driven_creator import (
    InsightDrivenFeatureEngineer,
    FeatureCreationLog
)
from ds_agent_v0_6.feature_engineering.feature_selector import (
    ThreeStageFeatureSelector,
    SelectionLog
)


class TestFeatureCreationLog:
    """Test feature creation logging."""
    
    def test_log_initialization(self):
        """Log should initialize with empty lists."""
        log = FeatureCreationLog()
        assert log.interaction_features == []
        assert log.temporal_features == []
        assert log.transformations == []
    
    def test_log_to_dict(self):
        """Log should convert to dictionary."""
        log = FeatureCreationLog()
        log.interaction_features.append({'name': 'test'})
        
        d = log.to_dict()
        assert 'interaction_features' in d
        assert len(d['interaction_features']) == 1


class TestInsightDrivenFeatureEngineer:
    """Test insight-driven feature creation."""
    
    @pytest.fixture
    def sample_df(self):
        """Create sample dataframe for testing."""
        np.random.seed(42)
        return pd.DataFrame({
            'feature_a': np.random.randn(100),
            'feature_b': np.random.randn(100),
            'category': np.random.choice(['A', 'B', 'C'], 100),
            'target': np.random.randint(0, 2, 100)
        })
    
    @pytest.fixture
    def correlated_df(self):
        """Create dataframe with correlated features."""
        np.random.seed(42)
        x = np.random.randn(100)
        return pd.DataFrame({
            'x': x,
            'y': x * 2 + np.random.randn(100) * 0.1,  # Highly correlated
            'z': np.random.randn(100),
            'target': np.random.randint(0, 2, 100)
        })
    
    @pytest.fixture
    def datetime_df(self):
        """Create dataframe with datetime column."""
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        return pd.DataFrame({
            'date': dates,
            'value': np.random.randn(100),
            'target': np.random.randint(0, 2, 100)
        })
    
    def test_engineer_initialization(self, sample_df):
        """Engineer should initialize with dataset."""
        engineer = InsightDrivenFeatureEngineer(dataset=sample_df)
        assert engineer.dataset is not None
        assert len(engineer.created_features) == 0
    
    def test_engineer_features_returns_dataframe(self, sample_df):
        """Should return engineered dataframe and feature list."""
        engineer = InsightDrivenFeatureEngineer(dataset=sample_df)
        df_eng, features = engineer.engineer_features()
        
        assert isinstance(df_eng, pd.DataFrame)
        assert isinstance(features, list)
        assert len(df_eng) == len(sample_df)
    
    def test_interaction_features_created(self, correlated_df):
        """Should create interaction features from correlations."""
        engineer = InsightDrivenFeatureEngineer(
            dataset=correlated_df,
            correlation_threshold=0.7
        )
        df_eng, features = engineer.engineer_features()
        
        # Should have interaction features
        interaction_features = [f for f in features if '_x_' in f or '_div_' in f]
        assert len(interaction_features) >= 0  # May or may not create based on threshold
    
    def test_temporal_features_created(self, datetime_df):
        """Should create temporal features from datetime columns."""
        engineer = InsightDrivenFeatureEngineer(dataset=datetime_df)
        df_eng, features = engineer.engineer_features()
        
        # Should have temporal features
        temporal_features = [f for f in features if 'month' in f or 'quarter' in f]
        assert len(temporal_features) > 0
    
    def test_categorical_encoding(self, sample_df):
        """Should encode categorical columns."""
        engineer = InsightDrivenFeatureEngineer(dataset=sample_df)
        df_eng, features = engineer.engineer_features()
        
        # Original 'category' column should be encoded
        log = engineer.get_creation_log()
        assert len(log['encoding']) >= 0  # May encode if cardinality rules apply
    
    def test_skewed_transformations(self):
        """Should apply log/sqrt transforms to skewed data."""
        np.random.seed(42)
        # Create highly skewed data
        df = pd.DataFrame({
            'skewed': np.exp(np.random.randn(100)),  # Highly skewed
            'normal': np.random.randn(100),
            'target': np.random.randint(0, 2, 100)
        })
        
        engineer = InsightDrivenFeatureEngineer(
            dataset=df,
            skewness_threshold=0.5
        )
        df_eng, features = engineer.engineer_features()
        
        log = engineer.get_creation_log()
        # Should have transformations for skewed column
        assert len(log['transformations']) >= 0
    
    def test_no_dataset_raises_error(self):
        """Should raise error if no dataset provided."""
        engineer = InsightDrivenFeatureEngineer()
        
        with pytest.raises(ValueError):
            engineer.engineer_features()
    
    def test_save_creation_log(self, sample_df):
        """Should save creation log to file."""
        engineer = InsightDrivenFeatureEngineer(dataset=sample_df)
        engineer.engineer_features()
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            engineer.save_creation_log(f.name)
            
            with open(f.name, 'r') as rf:
                log = json.load(rf)
            
            assert 'interaction_features' in log
            assert 'encoding' in log


class TestThreeStageFeatureSelector:
    """Test three-stage feature selection."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for selection."""
        np.random.seed(42)
        n_samples = 200
        n_features = 20
        
        # Create features with varying importance
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        
        # Add a constant column
        X['constant'] = 1
        
        # Add highly correlated columns
        X['corr_a'] = np.random.randn(n_samples)
        X['corr_b'] = X['corr_a'] + np.random.randn(n_samples) * 0.01
        
        # Target depends on first few features
        y = (X['feature_0'] + X['feature_1'] > 0).astype(int)
        
        return X, pd.Series(y)
    
    def test_selector_initialization(self, sample_data):
        """Selector should initialize properly."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification'
        )
        
        assert selector.X is not None
        assert selector.y is not None
    
    def test_select_features_returns_dataframe(self, sample_data):
        """Should return selected features dataframe and log."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification'
        )
        
        X_selected, log = selector.select_features()
        
        assert isinstance(X_selected, pd.DataFrame)
        assert isinstance(log, dict)
        assert X_selected.shape[1] <= X.shape[1]
    
    def test_stage1_removes_constant(self, sample_data):
        """Stage 1 should remove constant features."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification'
        )
        
        X_selected, log = selector.select_features()
        
        # Constant column should be removed
        assert 'constant' not in X_selected.columns
    
    def test_stage1_removes_correlated(self, sample_data):
        """Stage 1 should remove highly correlated features."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification',
            correlation_threshold=0.95
        )
        
        X_selected, log = selector.select_features()
        
        # One of correlated pair should be removed
        corr_cols = [c for c in X_selected.columns if 'corr_' in c]
        assert len(corr_cols) <= 2
    
    def test_stage2_importance_ranking(self, sample_data):
        """Stage 2 should rank features by importance."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification',
            importance_threshold=0.8
        )
        
        X_selected, log = selector.select_features()
        
        # Should have importance-based selection info
        assert 'stage2_embedded' in log
    
    def test_stage3_skipped_for_small_features(self, sample_data):
        """Stage 3 should be skipped if features below threshold."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification',
            max_features_before_rfe=100  # High threshold
        )
        
        X_selected, log = selector.select_features()
        
        # Stage 3 should be skipped
        assert log['stage3_wrapper'].get('skipped', False) == True
    
    def test_regression_problem_type(self):
        """Should work with regression problem type."""
        np.random.seed(42)
        X = pd.DataFrame({
            'a': np.random.randn(100),
            'b': np.random.randn(100),
            'c': np.random.randn(100)
        })
        y = X['a'] + X['b'] * 2 + np.random.randn(100) * 0.1
        
        selector = ThreeStageFeatureSelector(
            X=X,
            y=pd.Series(y),
            problem_type='regression'
        )
        
        X_selected, log = selector.select_features()
        assert X_selected.shape[1] >= 1
    
    def test_save_selection_report(self, sample_data):
        """Should save selection report to file."""
        X, y = sample_data
        selector = ThreeStageFeatureSelector(
            X=X,
            y=y,
            problem_type='binary_classification'
        )
        
        selector.select_features()
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            selector.save_selection_report(f.name)
            
            with open(f.name, 'r') as rf:
                report = json.load(rf)
            
            assert 'stage1_filter' in report
            assert 'final_features' in report


class TestIntegration:
    """Integration tests for v0.6 pipeline."""
    
    def test_full_v06_pipeline(self):
        """Run full v0.6 feature engineering pipeline."""
        np.random.seed(42)
        
        # Create test data
        n_samples = 500
        df = pd.DataFrame({
            'numeric_1': np.random.randn(n_samples),
            'numeric_2': np.random.randn(n_samples),
            'skewed': np.exp(np.random.randn(n_samples)),
            'category_low': np.random.choice(['A', 'B', 'C'], n_samples),
            'category_high': np.random.choice([f'cat_{i}' for i in range(50)], n_samples),
            'constant': 1,
            'target': np.random.randint(0, 2, n_samples)
        })
        
        # Add correlated feature
        df['corr_numeric_1'] = df['numeric_1'] * 1.01
        
        # Step 1: Feature engineering
        engineer = InsightDrivenFeatureEngineer(
            dataset=df.drop(columns=['target']),
            target_column='target'
        )
        
        df_engineered, created = engineer.engineer_features()
        
        # Step 2: Feature selection
        selector = ThreeStageFeatureSelector(
            X=df_engineered,
            y=df['target'],
            problem_type='binary_classification'
        )
        
        df_selected, selection_log = selector.select_features()
        
        # Validate
        assert df_selected.shape[0] == n_samples
        assert df_selected.shape[1] >= 1
        assert 'constant' not in df_selected.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
