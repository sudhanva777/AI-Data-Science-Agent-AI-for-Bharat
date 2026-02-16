"""
SQL Agent — SQL query handling.
"""

from typing import Dict, Any, List

from ai_ds_v2.agents.base_agent import BaseAgent
from ai_ds_v2.tools.sql_tools import SQLParseTool, SQLExecuteTool


class SQLAgent(BaseAgent):
    """
    Agent for SQL operations.

    Capabilities:
    - SQL query parsing and validation
    - Query execution (when database is configured)
    - Safety: blocks DROP/DELETE/TRUNCATE/ALTER
    """

    DEFAULT_TIMEOUT = 180

    def __init__(self, config: Dict = None):
        tools = [SQLParseTool(), SQLExecuteTool()]
        super().__init__(name="sql", tools=tools, config=config)

    def _execute_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = input_data.get("tool", "sql_parse")
        tool = self.tools.get(tool_name)

        if tool is None:
            tool = self.tools.get("sql_parse")

        if tool is None:
            return {"status": "error", "message": "No SQL tool available"}

        return tool.run(input_data)

    def _get_required_fields(self) -> List[str]:
        return []
