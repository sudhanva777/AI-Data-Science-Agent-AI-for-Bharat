"""
Profiling Summary Agent - Integrates outputs from v0.1, v0.2, v0.3
"""
from typing import Dict, Any
import pandas as pd

from ..core.base_agent import BaseAgent
from ..config.eda_config import AnalysisResult


class ProfilingSummaryAgent(BaseAgent):
    """
    Integrates profiling data from previous pipeline modules.
    
    Consolidates:
    - v0.1 Data Profiler outputs
    - v0.2 Quality Gatekeeper results
    - v0.3 Auto Cleaner metadata
    """
    
    def __init__(self):
        super().__init__(name="ProfilingSummaryAgent")
    
    def execute(self, data: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive profiling summary
        
        Args:
            data: Cleaned DataFrame
            context: Dictionary containing v0.1, v0.2, v0.3 outputs
            
        Returns:
            Consolidated profiling summary
        """
        self.log_info("Generating profiling summary...")
        
        v01_profile = context.get("v01_profile", {})
        v02_quality = context.get("v02_quality", {})
        v03_cleaned = context.get("v03_cleaned_meta", {})
        context_result = context.get("context_result", {})
        
        summary = {
            "dataset_shape": {
                "rows": len(data),
                "columns": len(data.columns),
                "memory_mb": data.memory_usage(deep=True).sum() / (1024**2)
            },
            "data_types": data.dtypes.value_counts().to_dict(),
            "missing_summary": {
                "total_missing": data.isna().sum().sum(),
                "columns_with_missing": data.columns[data.isna().any()].tolist()
            },
            "quality_flags": v02_quality.get("quality_flags", []),
            "cleaning_applied": v03_cleaned.get("transformations_applied", []),
            "v01_integration": bool(v01_profile),
            "v02_integration": bool(v02_quality),
            "v03_integration": bool(v03_cleaned)
        }
        
        self.log_info(f"Summary: {summary['dataset_shape']['rows']} rows, "
                     f"{summary['dataset_shape']['columns']} columns")
        
        return summary
