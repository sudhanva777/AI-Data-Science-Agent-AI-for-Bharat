"""
Data Loader Tool — wraps CSV/data loading from v1.0.
"""

import os
from typing import Dict, Any

import pandas as pd

from ai_ds_v2.tools.base_tool import BaseTool


class DataLoaderTool(BaseTool):
    """Loads datasets from CSV files."""

    def __init__(self):
        super().__init__(
            name="data_loader",
            description="Load a dataset from a CSV file",
        )

    def _run_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        data_path = input_data["data_path"]
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found: {data_path}")

        df = pd.read_csv(data_path)
        return {
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
            "data_path": data_path,
        }

    def get_schema(self) -> Dict[str, Any]:
        return {
            "input": {"data_path": "str — path to CSV file"},
            "output": {"rows": "int", "columns": "list[str]", "dtypes": "dict"},
        }
