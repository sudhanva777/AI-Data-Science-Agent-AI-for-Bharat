"""
EDA Tool — wraps v0.4 exploratory data analysis.
"""

import sys
from pathlib import Path
from typing import Dict, Any

import pandas as pd

from ai_ds_v2.tools.base_tool import BaseTool

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class EDATool(BaseTool):
    """Runs exploratory data analysis on a dataset."""

    def __init__(self):
        super().__init__(
            name="eda",
            description="Run EDA: distributions, correlations, visualizations",
        )

    def _run_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        import logging
        data_path = input_data.get("data_path") or input_data.get("dataset_path")
        logging.info(f"EDA DATASET: {data_path}")
        
        # HARD GUARD
        if not data_path:
             return {
                "success": False,
                "error": "Profiler blocked: dataset_path empty"
            }
            
        target_column = input_data.get("target_column", "")

        df = pd.read_csv(data_path)

        result = {
            "shape": list(df.shape),
            "describe": df.describe().to_dict(),
        }

        # Try v0.4 EDA agent
        try:
            from ds_agent_v0_4.eda_agent import EDAAgent
            eda = EDAAgent()
            eda_result = eda.run(df, target_column)
            result["v04_eda"] = eda_result
        except Exception:
            pass

        return result

    def get_schema(self) -> Dict[str, Any]:
        return {
            "input": {"data_path": "str", "target_column": "str"},
            "output": {"shape": "list", "describe": "dict"},
        }
