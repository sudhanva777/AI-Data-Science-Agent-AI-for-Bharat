"""
EDA Agent — exploratory data analysis and visualization.
"""

from typing import Dict, Any, List

from ai_ds_v2.agents.base_agent import BaseAgent
from ai_ds_v2.tools.eda_tool import EDATool
from ai_ds_v2.tools.visualization_tool import VisualizationTool


class EDAAgent(BaseAgent):
    """
    Agent for exploratory data analysis.

    Capabilities:
    - Distribution analysis
    - Correlation analysis
    - Visualization generation
    """

    DEFAULT_TIMEOUT = 600

    def __init__(self, config: Dict = None):
        tools = [EDATool(), VisualizationTool()]
        super().__init__(name="eda", tools=tools, config=config)

    def _execute_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = input_data.get("tool", "eda")
        tool = self.tools.get(tool_name)

        if tool is None:
            tool = self.tools.get("eda")

        if tool is None:
            return {"status": "error", "message": "No EDA tool available"}

        return tool.run(input_data)

    def _get_required_fields(self) -> List[str]:
        return []
