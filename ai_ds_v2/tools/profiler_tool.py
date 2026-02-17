"""
Profiler Tool — wraps v0.1 data profiling.
"""

import sys
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np

from ai_ds_v2.tools.base_tool import BaseTool

# Add project root so v0.x imports work
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class ProfilerTool(BaseTool):
    """Profiles a dataset — types, missing values, distributions."""

    def __init__(self):
        super().__init__(
            name="profiler",
            description="Profile dataset: types, missing values, statistics",
        )

    def _run_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        import logging
        data_path = input_data.get("data_path") or input_data.get("dataset_path")
        
        logging.info(f"PROFILER DATASET: {data_path}")
        
        # HARD GUARD
        if not data_path:
             return {
                "success": False,
                "error": "Profiler blocked: dataset_path empty"
            }
            
        target_column = input_data.get("target_column", "")

        df = pd.read_csv(data_path)

        if target_column and target_column not in df.columns:
            raise ValueError(f"Target '{target_column}' not in dataset")

        profile = {
            "rows": len(df),
            "columns": len(df.columns),
            "numerical_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=["object", "category"]).columns.tolist(),
            "missing_count": int(df.isna().sum().sum()),
            "missing_pct": round(df.isna().sum().sum() / max(df.size, 1) * 100, 2),
            "target_column": target_column,
        }

        # Try v0.1 profiler
        try:
            from ds_agent_v0_1.data_profiler import DataProfiler
            profiler = DataProfiler()
            v01_profile = profiler.profile(df)
            profile["v01_profile"] = v01_profile
        except Exception:
            pass

        return profile

    def get_schema(self) -> Dict[str, Any]:
        return {
            "input": {"data_path": "str", "target_column": "str"},
            "output": {"rows": "int", "columns": "int", "missing_count": "int"},
        }
