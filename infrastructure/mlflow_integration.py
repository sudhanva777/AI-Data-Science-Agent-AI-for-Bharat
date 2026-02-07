"""
MLflow Integration for AutoML Pipeline

Provides experiment tracking for:
- v0.6: Feature engineering metrics
- v0.7: Model training and evaluation
- v0.8: RL agent performance
"""

from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime


class AutoMLTracker:
    """
    MLflow wrapper for AutoML pipeline experiment tracking.
    Falls back gracefully if MLflow is not available.
    """
    
    def __init__(self, 
                 tracking_uri: str = "file:./mlruns",
                 experiment_name: str = "automl_pipeline"):
        """
        Initialize MLflow tracker.
        
        Args:
            tracking_uri: MLflow tracking URI
            experiment_name: Name of experiment
        """
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.mlflow = None
        self.exp_id = None
        self._active_run = None
        
        self._init_mlflow()
    
    def _init_mlflow(self):
        """Initialize MLflow if available."""
        try:
            import mlflow
            import mlflow.sklearn
            
            self.mlflow = mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            
            # Create experiment if doesn't exist
            try:
                self.exp_id = mlflow.create_experiment(self.experiment_name)
            except:
                exp = mlflow.get_experiment_by_name(self.experiment_name)
                if exp:
                    self.exp_id = exp.experiment_id
            
            mlflow.set_experiment(self.experiment_name)
            print(f"✓ MLflow initialized: {self.tracking_uri}")
            
        except ImportError:
            print("⚠️ MLflow not installed, tracking disabled")
            self.mlflow = None
    
    def start_run(self, run_name: str = None):
        """Start tracking a pipeline run."""
        if self.mlflow is None:
            return self  # Return self for context manager compatibility
        
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self._active_run = self.mlflow.start_run(run_name=run_name)
        return self._active_run
    
    def end_run(self):
        """End current run."""
        if self.mlflow and self._active_run:
            self.mlflow.end_run()
            self._active_run = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_run()
        return False
    
    # ==================== v0.6 Logging ====================
    
    def log_v06_features(self, n_created: int, n_selected: int, 
                         selection_time: float = 0):
        """Log v0.6 feature engineering metrics."""
        if self.mlflow is None:
            return
        
        self.mlflow.log_metric("features_created", n_created)
        self.mlflow.log_metric("features_selected", n_selected)
        self.mlflow.log_metric("feature_selection_time", selection_time)
        self.mlflow.log_metric("feature_reduction_ratio", 
                               n_selected / max(1, n_created))
    
    def log_feature_creation_log(self, log_path: str):
        """Log feature creation log as artifact."""
        if self.mlflow and Path(log_path).exists():
            self.mlflow.log_artifact(log_path)
    
    # ==================== v0.7 Logging ====================
    
    def log_v07_training(self, model_name: str, score: float, 
                        train_time: float, params: Dict = None):
        """Log v0.7 model training metrics."""
        if self.mlflow is None:
            return
        
        self.mlflow.log_metric(f"{model_name}_score", score)
        self.mlflow.log_metric(f"{model_name}_time", train_time)
        
        if params:
            # Flatten nested params and truncate keys
            flat_params = {}
            for k, v in params.items():
                key = f"{model_name}_{k}"[:250]  # MLflow key limit
                if isinstance(v, (int, float, str, bool)):
                    flat_params[key] = v
            
            if flat_params:
                self.mlflow.log_params(flat_params)
    
    def log_best_model(self, model: Any, model_name: str, metrics: Dict):
        """Log final best model."""
        if self.mlflow is None:
            return
        
        try:
            import mlflow.sklearn
            mlflow.sklearn.log_model(model, "best_model")
        except Exception as e:
            print(f"⚠️ Could not log model: {e}")
        
        self.mlflow.log_params({"best_model_name": model_name})
        
        # Log metrics
        clean_metrics = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                clean_metrics[k] = v
        
        if clean_metrics:
            self.mlflow.log_metrics(clean_metrics)
    
    def log_evaluation_report(self, report_path: str):
        """Log evaluation report as artifact."""
        if self.mlflow and Path(report_path).exists():
            self.mlflow.log_artifact(report_path)
    
    # ==================== v0.8 Logging ====================
    
    def log_v08_rl(self, agent_type: str, avg_reward: float, 
                   epsilon: float, total_episodes: int = 0):
        """Log v0.8 RL agent performance."""
        if self.mlflow is None:
            return
        
        self.mlflow.log_metric(f"rl_{agent_type}_reward", avg_reward)
        self.mlflow.log_metric(f"rl_{agent_type}_epsilon", epsilon)
        self.mlflow.log_metric(f"rl_{agent_type}_episodes", total_episodes)
    
    def log_rl_agent(self, agent_path: str, agent_type: str):
        """Log RL agent as artifact."""
        if self.mlflow and Path(agent_path).exists():
            self.mlflow.log_artifact(agent_path, f"rl_agents/{agent_type}")
    
    # ==================== General Logging ====================
    
    def log_param(self, key: str, value: Any):
        """Log a single parameter."""
        if self.mlflow:
            self.mlflow.log_param(key[:250], value)
    
    def log_metric(self, key: str, value: float, step: int = None):
        """Log a single metric."""
        if self.mlflow:
            self.mlflow.log_metric(key, value, step=step)
    
    def log_artifact(self, path: str, artifact_path: str = None):
        """Log an artifact file."""
        if self.mlflow and Path(path).exists():
            self.mlflow.log_artifact(path, artifact_path)
    
    def log_dict(self, data: Dict, filename: str):
        """Log dictionary as JSON artifact."""
        if self.mlflow is None:
            return
        
        import json
        import tempfile
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f, indent=2, default=str)
            temp_path = f.name
        
        self.mlflow.log_artifact(temp_path, filename)
    
    def set_tags(self, tags: Dict[str, str]):
        """Set run tags."""
        if self.mlflow:
            self.mlflow.set_tags(tags)
