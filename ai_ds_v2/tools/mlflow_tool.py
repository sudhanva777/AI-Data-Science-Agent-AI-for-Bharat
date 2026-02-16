"""
MLflow Tool — experiment tracking wrapper.
"""

from typing import Dict, Any

from ai_ds_v2.tools.base_tool import BaseTool


class MLflowTool(BaseTool):
    """Wraps MLflow experiment tracking."""

    def __init__(self):
        super().__init__(name="mlflow", description="Log experiments to MLflow")

    def _run_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        try:
            import mlflow

            experiment_name = input_data.get("experiment_name", "ai_ds_v2")
            mlflow.set_experiment(experiment_name)

            metrics = input_data.get("metrics", {})
            params = input_data.get("params", {})

            with mlflow.start_run():
                for k, v in params.items():
                    mlflow.log_param(k, v)
                for k, v in metrics.items():
                    mlflow.log_metric(k, v)

            return {"status": "logged", "experiment": experiment_name}

        except ImportError:
            return {"status": "skipped", "reason": "mlflow not installed"}

    def get_schema(self) -> Dict[str, Any]:
        return {
            "input": {"experiment_name": "str", "metrics": "dict", "params": "dict"},
            "output": {"status": "str"},
        }
