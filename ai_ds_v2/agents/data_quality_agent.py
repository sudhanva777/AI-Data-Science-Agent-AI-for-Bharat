"""
Data Quality Agent — profiling, cleaning, feature engineering.
"""

from typing import Dict, Any, List

from ai_ds_v2.agents.base_agent import BaseAgent
from ai_ds_v2.tools.profiler_tool import ProfilerTool
from ai_ds_v2.tools.data_loader_tool import DataLoaderTool


class DataQualityAgent(BaseAgent):
    """
    Agent for data quality operations.

    Capabilities:
    - Dataset profiling (types, missing values, distributions)
    - Data cleaning (missing values, outliers)
    - Feature engineering
    - Quality reports
    """

    DEFAULT_TIMEOUT = 300

    def __init__(self, config: Dict = None):
        tools = [ProfilerTool(), DataLoaderTool()]
        super().__init__(name="data_quality", tools=tools, config=config)

    def _execute_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = input_data.get("tool", "profiler")
        tool = self.tools.get(tool_name)

        if tool is None:
            # Default: run profiler
            tool = self.tools.get("profiler")

        if tool is None:
            return {"status": "error", "message": "No profiler tool available"}

        return tool.run(input_data)

    def _get_required_fields(self) -> List[str]:
        return []
