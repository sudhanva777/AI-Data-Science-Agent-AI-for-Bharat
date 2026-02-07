"""
Regression Tests for AutoML Pipeline.

Tests for:
- Deterministic output with fixed seeds
- Reproducibility across multiple runs
- Snapshot/hash comparison
"""

import pytest
import pandas as pd
import numpy as np
import hashlib
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def hash_dataframe(df: pd.DataFrame) -> str:
    """Create deterministic hash of DataFrame."""
    # Sort columns for consistency
    df_sorted = df[sorted(df.columns)]
    return hashlib.md5(
        pd.util.hash_pandas_object(df_sorted).values.tobytes()
    ).hexdigest()


def hash_list(lst: list) -> str:
    """Create hash of list."""
    return hashlib.md5(str(sorted(lst)).encode()).hexdigest()


class TestFeatureEngineeringDeterminism:
    """Ensure v0.6 produces identical outputs."""
    
    def test_feature_creation_deterministic(self, sample_classification_data):
        """Same input should produce same features."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        X, y = sample_classification_data
        
        # Run twice
        eng1 = InsightDrivenFeatureEngineer(dataset=X.copy())
        X1, f1 = eng1.engineer_features()
        
        eng2 = InsightDrivenFeatureEngineer(dataset=X.copy())
        X2, f2 = eng2.engineer_features()
        
        # Hashes should match
        assert hash_dataframe(X1) == hash_dataframe(X2)
        assert f1 == f2
    
    def test_feature_selection_deterministic(self, sample_classification_data):
        """Feature selection should be reproducible."""
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        sel1 = ThreeStageFeatureSelector(X_numeric.copy(), y.copy(), 'binary_classification')
        X1, _ = sel1.select_features()
        
        sel2 = ThreeStageFeatureSelector(X_numeric.copy(), y.copy(), 'binary_classification')
        X2, _ = sel2.select_features()
        
        assert list(X1.columns) == list(X2.columns)
        assert hash_dataframe(X1) == hash_dataframe(X2)


class TestAutoMLDeterminism:
    """Ensure v0.7 produces identical outputs."""
    
    def test_problem_detection_deterministic(self, sample_classification_data):
        """Problem type detection is deterministic."""
        from ds_agent_v0_7.automl.problem_detector import ProblemDetector
        
        X, y = sample_classification_data
        df = pd.concat([X, y], axis=1)
        
        results = [ProblemDetector.detect(df, 'target') for _ in range(5)]
        
        assert len(set(results)) == 1
    
    def test_data_split_deterministic(self, sample_classification_data):
        """Data splitting should produce same splits."""
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        
        X, y = sample_classification_data
        
        splitter = SmartDataSplitter()
        
        splits1 = splitter.split(X.copy(), y.copy(), 'binary_classification')
        splits2 = splitter.split(X.copy(), y.copy(), 'binary_classification')
        
        # Train indices should match
        pd.testing.assert_frame_equal(splits1['X_train'], splits2['X_train'])
        pd.testing.assert_series_equal(splits1['y_train'], splits2['y_train'])
    
    def test_baseline_ranking_deterministic(self, sample_classification_data):
        """Model ranking should be reproducible."""
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        r1 = trainer.stage1_baseline(X_numeric, y, cv=3)
        r2 = trainer.stage1_baseline(X_numeric, y, cv=3)
        
        # Rankings should match
        order1 = sorted(r1.keys(), key=lambda k: r1[k]['mean_cv_score'], reverse=True)
        order2 = sorted(r2.keys(), key=lambda k: r2[k]['mean_cv_score'], reverse=True)
        
        assert order1 == order2


class TestRLDeterminism:
    """Ensure v0.8 produces consistent outputs with fixed seeds."""
    
    def test_bandit_action_deterministic(self):
        """Bandit with ε=0 should be deterministic."""
        from ds_agent_v0_8.rl.contextual_bandit import ContextualBanditAgent
        
        actions = ['a', 'b', 'c']
        
        # Create two agents with same state
        np.random.seed(42)
        agent1 = ContextualBanditAgent(actions, epsilon=0.0)
        
        np.random.seed(42)
        agent2 = ContextualBanditAgent(actions, epsilon=0.0)
        
        state = {'n_rows': 100}
        
        # Same weights + ε=0 = same action
        a1 = agent1.select_action(state)
        a2 = agent2.select_action(state)
        
        assert a1 == a2
    
    def test_q_learning_update_deterministic(self):
        """Q-learning updates should be deterministic."""
        from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent
        
        actions = ['a', 'b']
        
        agent1 = QLearningAgent(actions, alpha=0.1, gamma=0.9, epsilon=0.0)
        agent2 = QLearningAgent(actions, alpha=0.1, gamma=0.9, epsilon=0.0)
        
        state = {'x': 1}
        next_state = {'x': 2}
        
        # Same updates
        agent1.update(state, 'a', 1.0, next_state, done=False)
        agent2.update(state, 'a', 1.0, next_state, done=False)
        
        # Q-tables should match
        assert agent1.q_table == agent2.q_table


class TestCrossRunConsistency:
    """Test consistency across separate 'runs'."""
    
    def test_full_pipeline_consistency(self, sample_classification_data, temp_output_dir):
        """Full pipeline should produce consistent results."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        
        X, y = sample_classification_data
        
        results = []
        for run in range(3):
            # Reset seeds
            np.random.seed(42)
            
            # Feature engineering
            eng = InsightDrivenFeatureEngineer(dataset=X.copy())
            X_eng, features = eng.engineer_features()
            
            # Selection
            X_numeric = X_eng.select_dtypes(include=[np.number])
            sel = ThreeStageFeatureSelector(X_numeric, y.copy(), 'binary_classification')
            X_sel, _ = sel.select_features()
            
            results.append({
                'n_engineered': X_eng.shape[1],
                'n_selected': X_sel.shape[1],
                'columns_hash': hash_list(list(X_sel.columns))
            })
        
        # All runs should match
        for i in range(1, len(results)):
            assert results[i] == results[0], f"Run {i} differs from run 0"


class TestSnapshotValidation:
    """Snapshot-style tests for output validation."""
    
    def test_model_pool_contents(self):
        """Model pool should contain expected models."""
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        
        pool = ModelPoolManager('binary_classification')
        models = pool.get_models()
        model_names = [name for name, _ in models]
        
        # Should have key models
        expected = ['RandomForest', 'XGBoost', 'LightGBM']
        for exp in expected:
            # At least one should contain the expected name
            assert any(exp.lower() in name.lower() for name in model_names), \
                f"Missing expected model: {exp}"
    
    def test_rl_actions_consistent(self, temp_output_dir):
        """RL actions should be consistent."""
        from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
        
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        # Actions should include key models
        actions = rl.actions
        
        assert len(actions) >= 3
        assert all(isinstance(a, str) for a in actions)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
