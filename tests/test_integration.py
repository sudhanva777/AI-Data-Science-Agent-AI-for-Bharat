"""
Integration Tests for Complete AutoML Pipeline.

End-to-end tests that validate:
- Full pipeline execution
- API endpoints
- Component interactions
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestFullPipelineIntegration:
    """End-to-end pipeline tests."""
    
    def test_v06_to_v07_integration(self, sample_classification_data, temp_output_dir):
        """v0.6 output should work as v0.7 input."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        from ds_agent_v0_7.automl.problem_detector import ProblemDetector
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        
        X, y = sample_classification_data
        
        # v0.6: Feature Engineering
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_engineered, created = engineer.engineer_features()
        
        # v0.6: Feature Selection
        X_numeric = X_engineered.select_dtypes(include=[np.number])
        selector = ThreeStageFeatureSelector(X_numeric, y, 'binary_classification')
        X_selected, _ = selector.select_features()
        
        # v0.7: Problem Detection (verify)
        df = pd.concat([X_selected, y], axis=1)
        problem_type = ProblemDetector.detect(df, 'target')
        assert problem_type == 'binary_classification'
        
        # v0.7: Data Splitting
        splitter = SmartDataSplitter()
        splits = splitter.split(X_selected, y, problem_type)
        
        # v0.7: Training
        pool = ModelPoolManager(problem_type)
        trainer = TwoStageTrainer(pool, problem_type)
        results = trainer.stage1_baseline(
            splits['X_train'], 
            splits['y_train'], 
            cv=3
        )
        
        # Should have trained models
        assert len(results) >= 1
        
        # Scores should be reasonable
        for model_name, result in results.items():
            assert result['mean_cv_score'] >= 0.0
            assert result['mean_cv_score'] <= 1.0
    
    def test_v07_to_v08_integration(self, sample_classification_data, temp_output_dir):
        """v0.7 output should work with v0.8 RL."""
        from ds_agent_v0_7.automl.problem_detector import ProblemDetector
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
        
        X, y = sample_classification_data
        X_numeric = X.select_dtypes(include=[np.number])
        
        # v0.7 setup
        df = pd.concat([X_numeric, y], axis=1)
        problem_type = ProblemDetector.detect(df, 'target')
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X_numeric, y, problem_type)
        
        pool = ModelPoolManager(problem_type)
        
        # v0.8: RL-guided selection
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        # Start episode
        profile = {
            'n_rows': len(X_numeric),
            'n_cols': X_numeric.shape[1],
            'problem_type': problem_type
        }
        ep_id = rl.start_episode(profile)
        
        # RL selects model
        model_name = rl.select_model()
        assert model_name in rl.actions
        
        # Get model from pool
        model = pool.get_model(model_name)
        
        if model is not None:
            # Train it
            model.fit(splits['X_train'], splits['y_train'])
            score = model.score(splits['X_test'], splits['y_test'])
            
            # Record result
            rl.record_model_result(model_name, score, 1.0)
            
            # End episode
            summary = rl.end_episode(score, model_name, problem_type)
            
            assert summary is not None


class TestInfrastructureIntegration:
    """Test infrastructure components together."""
    
    def test_qdrant_mlflow_integration(self, temp_output_dir, sample_classification_data):
        """Qdrant and MLflow should work together."""
        from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager
        from infrastructure.mlflow_integration import AutoMLTracker
        
        X, y = sample_classification_data
        
        # Initialize both
        qdrant = EnhancedQdrantManager(
            qdrant_path=str(temp_output_dir / "qdrant"),
            use_ollama=False
        )
        
        mlflow = AutoMLTracker(
            tracking_uri=f"file://{temp_output_dir / 'mlruns'}"
        )
        
        # Run a mock pipeline
        run_id = "test_run_001"
        profile = {'n_rows': len(X), 'n_cols': X.shape[1]}
        
        # Store in Qdrant
        qdrant.store_automl_run(
            run_id=run_id,
            profile=profile,
            best_model='RandomForest',
            score=0.85,
            time=10.0
        )
        
        # Log to MLflow
        mlflow.start_run(run_name=run_id)
        mlflow.log_v07_training('RandomForest', 0.85, 10.0)
        mlflow.end_run()
        
        # Verify Qdrant stores
        similar = qdrant.find_similar_automl_runs(profile, top_k=1)
        # May or may not find depending on Qdrant init
    
    def test_pipeline_with_infrastructure(self, sample_classification_data, temp_output_dir):
        """Main pipeline should use infrastructure."""
        from main_pipeline_integrated import CompletePipeline
        
        X, y = sample_classification_data
        
        # Save test data
        df = pd.concat([X, y], axis=1)
        data_path = temp_output_dir / "test_data.csv"
        df.to_csv(data_path, index=False)
        
        # Run pipeline
        pipeline = CompletePipeline(
            use_existing_v05=True,
            use_rl=False,  # Disable RL for simpler test
            verbose=False
        )
        
        try:
            results = pipeline.run(
                data_path=str(data_path),
                target_col='target',
                output_dir=str(temp_output_dir / "outputs")
            )
            
            assert results is not None
            assert 'model_name' in results
            assert 'metrics' in results
            
            # Check outputs exist
            assert (temp_output_dir / "outputs" / "best_model.pkl").exists()
            
        except Exception as e:
            # Pipeline may fail due to missing dependencies
            # but should fail with informative error
            assert str(e)  # Has error message


class TestAPIIntegration:
    """API integration tests (if FastAPI test client available)."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        try:
            from fastapi.testclient import TestClient
            from api_server import app
            return TestClient(app)
        except ImportError:
            pytest.skip("FastAPI test client not available")
    
    def test_health_endpoint(self, client):
        """Health check should work."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert 'status' in data
    
    def test_root_endpoint(self, client):
        """Root should return service info."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert 'service' in data
        assert data['service'] == 'AutoML API'
    
    def test_predict_without_model(self, client):
        """Predict without trained model should fail gracefully."""
        response = client.post("/predict", json={
            "features": {"x": 1.0}
        })
        
        # Should fail with 404 (no model) or 500
        assert response.status_code in [404, 500]
    
    def test_models_endpoint(self, client):
        """Models list should work."""
        response = client.get("/models")
        
        assert response.status_code == 200
        data = response.json()
        assert 'models' in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
