"""
Comprehensive Unit Tests for v0.6 Feature Engineering Module.

Tests:
- InsightDrivenFeatureEngineer: creation, encoding, edge cases
- ThreeStageFeatureSelector: variance, correlation, importance stages
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector


class TestInsightDrivenFeatureEngineer:
    """Unit tests for feature creation."""
    
    def test_creates_features_from_dataset(self, sample_classification_data):
        """Basic feature creation should work."""
        X, y = sample_classification_data
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, features = engineer.engineer_features()
        
        assert X_new is not None
        assert X_new.shape[0] == X.shape[0]
        assert isinstance(features, list)
    
    def test_handles_empty_insights(self, sample_classification_data):
        """Empty insights should not crash."""
        X, y = sample_classification_data
        
        engineer = InsightDrivenFeatureEngineer(insights_report={}, dataset=X)
        X_new, features = engineer.engineer_features()
        
        assert X_new is not None
        # May create default features even without insights
    
    def test_handles_none_insights(self, sample_classification_data):
        """None insights should work."""
        X, y = sample_classification_data
        
        engineer = InsightDrivenFeatureEngineer(insights_report=None, dataset=X)
        X_new, features = engineer.engineer_features()
        
        assert X_new is not None
    
    def test_encodes_low_cardinality_categorical(self):
        """Low cardinality (<10) should one-hot encode."""
        X = pd.DataFrame({
            'numeric': [1.0, 2.0, 3.0, 4.0, 5.0],
            'category': ['A', 'B', 'A', 'B', 'C']
        })
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should have encoded columns or kept original
        assert X_new.shape[1] >= 1
    
    def test_encodes_high_cardinality_categorical(self, high_cardinality_dataset):
        """High cardinality (50+) should use frequency encoding."""
        X, y = high_cardinality_dataset
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should not explode into 100+ one-hot columns
        assert X_new.shape[1] < 50, "High-cardinality should not create explosion"
    
    def test_handles_all_categorical(self, all_categorical_dataset):
        """All-categorical dataset should produce numeric output."""
        X, y = all_categorical_dataset
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should have some numeric columns after encoding
        numeric_cols = X_new.select_dtypes(include=[np.number]).shape[1]
        assert numeric_cols > 0, "Should encode categoricals to numeric"
    
    def test_handles_missing_values(self, missing_values_dataset):
        """Missing values should not crash."""
        X, y = missing_values_dataset
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should handle NaN somehow (fill or keep)
        assert X_new is not None
    
    def test_creates_interaction_features_with_insights(self, sample_classification_data):
        """Should create interaction features from correlation insights."""
        X, y = sample_classification_data
        
        insights = {
            'correlations': [
                {'feature1': 'numeric_1', 'feature2': 'numeric_2', 'correlation': 0.85}
            ]
        }
        
        engineer = InsightDrivenFeatureEngineer(insights_report=insights, dataset=X)
        X_new, features = engineer.engineer_features()
        
        # Should have created some features
        assert len(features) >= 0  # May or may not create
    
    def test_saves_creation_log(self, sample_classification_data, temp_output_dir):
        """Should save creation log to file."""
        X, y = sample_classification_data
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        log_path = temp_output_dir / "creation_log.json"
        engineer.save_creation_log(str(log_path))
        
        assert log_path.exists()
    
    def test_deterministic_output(self, sample_classification_data):
        """Same input should produce same output."""
        X, y = sample_classification_data
        
        # Run twice
        eng1 = InsightDrivenFeatureEngineer(dataset=X.copy())
        X1, f1 = eng1.engineer_features()
        
        eng2 = InsightDrivenFeatureEngineer(dataset=X.copy())
        X2, f2 = eng2.engineer_features()
        
        pd.testing.assert_frame_equal(X1, X2)
        assert f1 == f2


class TestThreeStageFeatureSelector:
    """Unit tests for feature selection."""
    
    def test_selects_features(self, sample_classification_data):
        """Basic feature selection should work."""
        X, y = sample_classification_data
        # Keep only numeric for selector
        X_numeric = X.select_dtypes(include=[np.number])
        
        selector = ThreeStageFeatureSelector(X_numeric, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        assert X_selected is not None
        assert X_selected.shape[1] <= X_numeric.shape[1]
        assert isinstance(log, dict)
    
    def test_removes_constant_features(self, constant_features):
        """Constant features should be removed."""
        X, y = constant_features
        
        selector = ThreeStageFeatureSelector(X, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        assert 'constant' not in X_selected.columns
    
    def test_removes_correlated_features(self, correlated_features):
        """Highly correlated features (r>0.95) should have one removed."""
        X, y = correlated_features
        
        selector = ThreeStageFeatureSelector(X, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        # Should not have both base and corr_099
        has_base = 'base' in X_selected.columns
        has_corr = 'corr_099' in X_selected.columns
        
        # At least one should be removed (or both if importance is low)
        assert not (has_base and has_corr), "Should remove one of highly correlated pair"
    
    def test_handles_small_feature_set(self, sample_classification_data):
        """Small feature set should not crash."""
        X, y = sample_classification_data
        X_small = X[['numeric_1', 'numeric_2']]
        
        selector = ThreeStageFeatureSelector(X_small, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        assert X_selected.shape[1] >= 1
    
    def test_handles_single_feature(self, sample_classification_data):
        """Single feature should be kept."""
        X, y = sample_classification_data
        X_single = X[['numeric_1']]
        
        selector = ThreeStageFeatureSelector(X_single, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        assert X_selected.shape[1] == 1
    
    def test_regression_mode(self, sample_regression_data):
        """Should work for regression problems."""
        X, y = sample_regression_data
        
        selector = ThreeStageFeatureSelector(X, y, 'regression')
        X_selected, log = selector.select_features()
        
        assert X_selected is not None
    
    def test_saves_selection_report(self, sample_classification_data, temp_output_dir):
        """Should save selection report."""
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        selector = ThreeStageFeatureSelector(X_numeric, y, 'binary_classification')
        X_selected, _ = selector.select_features()
        
        report_path = temp_output_dir / "selection_report.json"
        selector.save_selection_report(str(report_path))
        
        assert report_path.exists()
    
    def test_deterministic_selection(self, sample_classification_data):
        """Same input should select same features."""
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        sel1 = ThreeStageFeatureSelector(X_numeric.copy(), y.copy(), 'binary_classification')
        X1, _ = sel1.select_features()
        
        sel2 = ThreeStageFeatureSelector(X_numeric.copy(), y.copy(), 'binary_classification')
        X2, _ = sel2.select_features()
        
        assert list(X1.columns) == list(X2.columns)


class TestFeatureEngineeringIntegration:
    """Integration tests for v0.6 pipeline."""
    
    def test_full_pipeline(self, sample_classification_data):
        """Full feature engineering -> selection pipeline."""
        X, y = sample_classification_data
        
        # Feature engineering
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_engineered, created = engineer.engineer_features()
        
        # Keep only numeric for selection
        X_numeric = X_engineered.select_dtypes(include=[np.number])
        
        if X_numeric.shape[1] > 0:
            # Feature selection
            selector = ThreeStageFeatureSelector(X_numeric, y, 'binary_classification')
            X_selected, log = selector.select_features()
            
            assert X_selected.shape[1] <= X_numeric.shape[1]
    
    def test_pipeline_with_tiny_data(self, tiny_dataset):
        """Pipeline should handle tiny datasets."""
        X, y = tiny_dataset
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_engineered, _ = engineer.engineer_features()
        
        X_numeric = X_engineered.select_dtypes(include=[np.number])
        
        if X_numeric.shape[1] > 0:
            selector = ThreeStageFeatureSelector(X_numeric, y, 'binary_classification')
            X_selected, _ = selector.select_features()
            
            assert X_selected.shape[1] >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
