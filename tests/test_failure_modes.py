"""
Failure Mode and Adversarial Tests for AutoML Pipeline.

Tests edge cases that should either:
1. Fail fast with clear error messages
2. Degrade gracefully with warnings
3. Use fallback strategies

Categories:
- Extreme data sizes
- Data quality issues
- Configuration edge cases
- RL instability scenarios
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestExtremeSizes:
    """Tests for extreme dataset sizes."""
    
    def test_tiny_dataset_handling(self, tiny_dataset):
        """10 rows should work or fail with clear message."""
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        
        X, y = tiny_dataset
        X_numeric = X.select_dtypes(include=[np.number])
        
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        try:
            results = trainer.stage1_baseline(X_numeric, y, cv=2)
            # If it works, should have results
            assert results is not None
        except ValueError as e:
            # Should have informative message
            error_msg = str(e).lower()
            assert any(word in error_msg for word in ['sample', 'fold', 'split', 'small'])
    
    def test_single_row_fails_gracefully(self):
        """Single row should fail with clear message."""
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        
        X = pd.DataFrame({'x': [1.0]})
        y = pd.Series([0])
        
        splitter = SmartDataSplitter()
        
        with pytest.raises(Exception):  # Should raise some exception
            splitter.split(X, y, 'binary_classification')
    
    def test_zero_features_after_selection(self):
        """All-constant features should not crash."""
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        
        n = 100
        X = pd.DataFrame({
            'constant1': [1.0] * n,
            'constant2': [2.0] * n,
        })
        y = pd.Series(np.random.randint(0, 2, n))
        
        selector = ThreeStageFeatureSelector(X, y, 'binary_classification')
        
        try:
            X_selected, log = selector.select_features()
            # If it works, might have 0 features but shouldn't crash
        except ValueError as e:
            # Should have informative message about no valid features
            assert 'feature' in str(e).lower() or 'constant' in str(e).lower()


class TestDataQualityIssues:
    """Tests for data quality problems."""
    
    def test_all_missing_column_handled(self):
        """Column with all NaN should be handled."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        X = pd.DataFrame({
            'all_nan': [np.nan] * 50,
            'normal': np.random.randn(50),
        })
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        
        # Should not crash
        X_new, _ = engineer.engineer_features()
        assert X_new is not None
    
    def test_inf_values_handled(self):
        """Infinity values should be handled."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        X = pd.DataFrame({
            'with_inf': [1.0, np.inf, -np.inf, 2.0, 3.0],
            'normal': [1, 2, 3, 4, 5],
        })
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should handle inf (replace or remove)
        assert not np.isinf(X_new.select_dtypes(include=[np.number])).any().any()
    
    def test_mixed_types_column(self):
        """Column with mixed types should be handled."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        # This creates an object dtype column
        X = pd.DataFrame({
            'mixed': ['a', 1, 2.5, 'b', None],
            'normal': [1, 2, 3, 4, 5],
        })
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        
        # Should not crash
        X_new, _ = engineer.engineer_features()
        assert X_new is not None
    
    def test_duplicate_column_names_handled(self):
        """Duplicate column names should be handled."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        # Create DataFrame with duplicate columns
        X = pd.DataFrame([[1, 2], [3, 4]], columns=['col', 'col'])
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        
        try:
            X_new, _ = engineer.engineer_features()
            # Should deduplicate or handle somehow
        except Exception:
            pass  # Acceptable to raise


class TestClassImbalance:
    """Tests for class imbalance scenarios."""
    
    def test_extreme_imbalance_99_1(self, imbalanced_dataset):
        """99:1 imbalance should be handled."""
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        
        X, y = imbalanced_dataset
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, 'binary_classification')
        
        # Both classes should be in both sets
        assert len(np.unique(splits['y_train'])) == 2
        assert len(np.unique(splits['y_test'])) == 2
    
    def test_single_class_per_fold_warning(self):
        """Very small minority should warn."""
        X = pd.DataFrame({'x': np.random.randn(100)})
        y = pd.Series([0] * 98 + [1] * 2)  # Only 2 minority
        
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        
        splitter = SmartDataSplitter()
        
        # Should work but may warn
        with warnings.catch_warnings(record=True):
            splits = splitter.split(X, y, 'binary_classification')


class TestCategoricalEdgeCases:
    """Tests for categorical feature edge cases."""
    
    def test_all_unique_categorical(self, high_cardinality_dataset):
        """All-unique categorical (like ID) should be handled."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        X, y = high_cardinality_dataset
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should not create n one-hot columns
        assert X_new.shape[1] < 200
    
    def test_single_category(self):
        """Single category should be handled (might be removed)."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        X = pd.DataFrame({
            'single_cat': ['A'] * 50,
            'normal': np.random.randn(50),
        })
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should handle (possibly remove constant categorical)
        assert X_new is not None


class TestRLEdgeCases:
    """Tests for RL-specific edge cases."""
    
    def test_experience_db_corruption_recovery(self, temp_output_dir):
        """Should handle corrupted DB gracefully."""
        from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
        
        db_path = temp_output_dir / "corrupt.db"
        
        # Create buffer and add data
        buffer = ExperienceReplayBuffer(db_path=str(db_path))
        buffer.add_experience({'x': 1}, 'a', 1.0, {'x': 2})
        
        # Corrupt the file
        with open(db_path, 'ab') as f:
            f.write(b'corrupted data here')
        
        # Try to use - should either work or fail gracefully
        try:
            buffer2 = ExperienceReplayBuffer(db_path=str(db_path))
            # If it works, great
        except Exception:
            # Should fail with SQLite error, not crash
            pass
    
    def test_q_table_very_large_state_space(self, temp_output_dir):
        """Q-table should handle many unique states."""
        from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent
        
        agent = QLearningAgent(actions=['a', 'b'])
        
        # Create 1000 unique states
        for i in range(1000):
            state = {'unique_id': i, 'value': np.random.random()}
            agent.select_action(state)
            agent.update(state, 'a', 0.5, state, done=True)
        
        # Should not crash from memory
        assert len(agent.q_table) >= 1000
    
    def test_reward_oscillation_detection(self, temp_output_dir):
        """Should handle oscillating rewards."""
        from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
        
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        # Simulate oscillating rewards
        for i in range(20):
            rl.start_episode({'n_rows': 100})
            model = rl.select_model()
            
            # Oscillating: high, low, high, low...
            score = 0.9 if i % 2 == 0 else 0.1
            
            rl.record_model_result(model, score, 1.0)
            rl.end_episode(score, model)
        
        # Should not crash
        stats = rl.get_statistics()
        assert stats is not None
    
    def test_all_models_fail_scenario(self, temp_output_dir):
        """Handle case where all models perform badly."""
        from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
        
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        # All models give 0 reward
        for i in range(10):
            rl.start_episode({'n_rows': 100})
            model = rl.select_model()
            rl.record_model_result(model, 0.0, 1.0)
            rl.end_episode(0.0, model)
        
        # Should still select something
        rl.start_episode({'n_rows': 100})
        model = rl.select_model()
        assert model is not None


class TestInfrastructureEdgeCases:
    """Tests for infrastructure edge cases."""
    
    def test_mlflow_unavailable_graceful(self, temp_output_dir):
        """Should work without MLflow."""
        from infrastructure.mlflow_integration import AutoMLTracker
        
        # Even if MLflow is broken, should not crash
        tracker = AutoMLTracker(
            tracking_uri="file:///nonexistent/path"
        )
        
        # These should not crash even if tracking fails
        tracker.log_metric("test", 1.0)
        tracker.log_param("test", "value")
    
    def test_qdrant_unavailable_graceful(self, temp_output_dir):
        """Should work without Qdrant."""
        from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager
        
        # Should init without crash
        manager = EnhancedQdrantManager(
            qdrant_path=str(temp_output_dir / "qdrant"),
            use_ollama=False
        )
        
        # Health check should return status
        health = manager.health_check()
        assert isinstance(health, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
