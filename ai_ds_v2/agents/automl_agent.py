"""
AutoML Agent — model training and explainability.
"""

from typing import Dict, Any, List

from ai_ds_v2.agents.base_agent import BaseAgent
from ai_ds_v2.tools.automl_tool import AutoMLTool
from ai_ds_v2.tools.mlflow_tool import MLflowTool


class AutoMLAgent(BaseAgent):
    """
    Agent for automated machine learning.

    Capabilities:
    - AutoML model training (v0.7 pipeline)
    - Model explainability
    - MLflow experiment logging
    """

    DEFAULT_TIMEOUT = 3600

    def __init__(self, config: Dict = None):
        tools = [AutoMLTool(), MLflowTool()]
        super().__init__(name="automl", tools=tools, config=config)

    def _execute_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = input_data.get("tool", "automl")
        tool = self.tools.get(tool_name)

        if tool is None:
            tool = self.tools.get("automl")

        if tool is None:
            return {"status": "error", "message": "No AutoML tool available"}

        return tool.run(input_data)

    def _get_required_fields(self) -> List[str]:
        return []
