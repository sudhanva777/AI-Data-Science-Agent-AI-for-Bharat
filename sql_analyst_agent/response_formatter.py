"""
Response Formatter
AI Data Science Employee v2.0 – SQL Analyst Agent
Converts result DataFrame to structured output for frontend and downstream agents.
Handles JSON serialization, table formatting, and EDA Agent handoff payload.
"""

import logging
import json
import math
from typing import Dict, Any, Optional, List
from datetime import datetime, date
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class ResponseFormatter:
    """
    Converts pandas DataFrame from execution engine to:
    - Structured JSON for frontend rendering
    - Summary statistics for quick insight
    - EDA Agent handoff payload
    - Serialization-safe format (handles NaN, Inf, datetime types)
    """

    def format_for_frontend(
        self,
        df: pd.DataFrame,
        original_question: str,
        sql_query: str,
        include_stats: bool = True
    ) -> Dict[str, Any]:
        """
        Produces the complete structured response for the API endpoint.
        """
        if df.empty:
            return {
                "status": "success",
                "message": "Query returned no results.",
                "question": original_question,
                "sql_query": sql_query,
                "row_count": 0,
                "column_count": 0,
                "columns": [],
                "data": [],
                "summary_stats": {},
                "metadata": self._build_metadata(df, sql_query)
            }

        columns = list(df.columns)
        data = self._serialize_dataframe(df)
        summary_stats = self._compute_summary_stats(df) if include_stats else {}

        return {
            "status": "success",
            "message": f"Query returned {len(df)} rows.",
            "question": original_question,
            "sql_query": sql_query,
            "row_count": len(df),
            "column_count": len(columns),
            "columns": columns,
            "data": data,
            "summary_stats": summary_stats,
            "metadata": self._build_metadata(df, sql_query)
        }

    def format_for_eda_agent(self, df: pd.DataFrame, context: Dict) -> Dict[str, Any]:
        """
        Packages DataFrame and context for handoff to EDA & Insight Agent.
        Conforms to the format expected by v0.4/v0.5 pipeline wrappers.
        """
        return {
            "source": "sql_analyst_agent",
            "dataframe": df,                   # passed in memory, not serialized
            "dataframe_json": self._serialize_dataframe(df),
            "columns": list(df.columns),
            "row_count": len(df),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "context": context,
            "timestamp": datetime.now().isoformat()
        }

    def format_error(self, error: Exception, question: str, sql: Optional[str] = None) -> Dict[str, Any]:
        """
        Formats error responses consistently for the API layer.
        """
        return {
            "status": "error",
            "message": str(error),
            "question": question,
            "sql_query": sql,
            "row_count": 0,
            "data": [],
            "timestamp": datetime.now().isoformat()
        }

    def _serialize_dataframe(self, df: pd.DataFrame) -> List[Dict]:
        """
        Converts DataFrame rows to JSON-serializable list of dicts.
        Handles: NaN → null, Inf → null, datetime → ISO string, numpy types → Python types.
        """
        records = []
        for _, row in df.iterrows():
            record = {}
            for col, val in row.items():
                record[col] = self._serialize_value(val)
            records.append(record)
        return records

    def _serialize_value(self, val: Any) -> Any:
        """Converts a single value to JSON-safe Python type."""
        if val is None:
            return None
        if isinstance(val, float):
            if math.isnan(val) or math.isinf(val):
                return None
            return round(val, 6)
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            if math.isnan(float(val)) or math.isinf(float(val)):
                return None
            return round(float(val), 6)
        if isinstance(val, (datetime, date)):
            return val.isoformat()
        if isinstance(val, np.bool_):
            return bool(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
        if pd.isna(val) if not isinstance(val, (list, dict)) else False:
            return None
        return val

    def _compute_summary_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Lightweight summary stats per column — feeds frontend quick insights.
        """
        stats = {}

        for col in df.columns:
            col_stats = {"dtype": str(df[col].dtype)}
            null_count = int(df[col].isna().sum())
            col_stats["null_count"] = null_count
            col_stats["null_pct"] = round(null_count / len(df) * 100, 2)

            if pd.api.types.is_numeric_dtype(df[col]):
                desc = df[col].describe()
                col_stats["min"] = self._serialize_value(desc.get("min"))
                col_stats["max"] = self._serialize_value(desc.get("max"))
                col_stats["mean"] = self._serialize_value(desc.get("mean"))
                col_stats["std"] = self._serialize_value(desc.get("std"))
                col_stats["median"] = self._serialize_value(df[col].median())

            elif pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
                col_stats["unique_count"] = int(df[col].nunique())
                top_values = df[col].value_counts().head(5).to_dict()
                col_stats["top_values"] = {
                    str(k): int(v) for k, v in top_values.items()
                }

            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                col_stats["min_date"] = self._serialize_value(df[col].min())
                col_stats["max_date"] = self._serialize_value(df[col].max())

            stats[col] = col_stats

        return stats

    def _build_metadata(self, df: pd.DataFrame, sql: str) -> Dict[str, Any]:
        """Execution metadata from DataFrame attrs (set by execution engine)."""
        return {
            "execution_time_seconds": df.attrs.get("execution_time_seconds"),
            "truncated": df.attrs.get("truncated", False),
            "sql_length": len(sql),
            "timestamp": datetime.now().isoformat()
        }

    def to_json_string(self, response: Dict) -> str:
        """Serializes the full response to a JSON string safely."""
        # Remove non-serializable dataframe objects if present
        safe_response = {k: v for k, v in response.items() if k != "dataframe"}
        return json.dumps(safe_response, default=str, indent=2)
