"""
Context Agent - Processes business/domain context and prioritizes features
"""
import pandas as pd
from typing import Dict, Any, Optional, List
import numpy as np

from ..core.base_agent import BaseAgent
from ..config.eda_config import AnalysisContext, AnalysisResult


class ContextAgent(BaseAgent):
    """
    Processes business context and prioritizes features for analysis.
    
    Responsibilities:
    - Parse and validate business context
    - Identify target variable and its type
    - Prioritize features based on business relevance
    - Detect data characteristics (time series, geo, text, etc.)
    - Create analysis roadmap
    """
    
    def __init__(self):
        super().__init__(name="ContextAgent")
    
    def execute(
        self, 
        data: pd.DataFrame,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process business context and create analysis strategy
        
        Args:
            data: Input DataFrame
            context: Dictionary with 'context' key containing AnalysisContext
            
        Returns:
            Dictionary with processed context and feature priorities
        """
        self.log_info("Processing business context...")
        
        # Extract context
        analysis_context = context.get("context") if context else None
        if analysis_context is None:
            analysis_context = AnalysisContext()
            self.log_warning("No context provided, using defaults")
        
        # Detect data characteristics
        data_characteristics = self._detect_data_characteristics(data)
        
        # Identify target variable
        target_info = self._identify_target(data, analysis_context)
        
        # Prioritize features
        feature_priorities = self._prioritize_features(
            data, 
            analysis_context, 
            target_info
        )
        
        # Create analysis roadmap
        roadmap = self._create_analysis_roadmap(
            data_characteristics,
            target_info,
            feature_priorities
        )
        
        result = {
            "context": analysis_context,
            "data_characteristics": data_characteristics,
            "target_info": target_info,
            "feature_priorities": feature_priorities,
            "analysis_roadmap": roadmap,
            "metadata": {
                "n_rows": len(data),
                "n_columns": len(data.columns),
                "memory_usage_mb": data.memory_usage(deep=True).sum() / 1024**2
            }
        }
        
        self._log_summary(result)
        
        return result
    
    def _detect_data_characteristics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Detect key characteristics of the dataset"""
        characteristics = {
            "has_time_series": False,
            "has_categorical": False,
            "has_numeric": False,
            "has_text": False,
            "has_geo": False,
            "potential_time_columns": [],
            "high_cardinality_columns": [],
            "id_columns": []
        }
        
        for col in data.columns:
            dtype = data[col].dtype
            n_unique = data[col].nunique()
            n_total = len(data)
            
            # Numeric detection
            if pd.api.types.is_numeric_dtype(dtype):
                characteristics["has_numeric"] = True
            
            # Categorical detection
            elif pd.api.types.is_categorical_dtype(dtype) or dtype == 'object':
                characteristics["has_categorical"] = True
                
                # High cardinality
                if n_unique > 50 and n_unique < n_total * 0.9:
                    characteristics["high_cardinality_columns"].append(col)
            
            # Time column detection
            if pd.api.types.is_datetime64_any_dtype(dtype):
                characteristics["has_time_series"] = True
                characteristics["potential_time_columns"].append(col)
            elif 'date' in col.lower() or 'time' in col.lower():
                try:
                    pd.to_datetime(data[col], errors='raise')
                    characteristics["potential_time_columns"].append(col)
                    characteristics["has_time_series"] = True
                except:
                    pass
            
            # ID column detection (unique or near-unique)
            if n_unique == n_total or n_unique > n_total * 0.95:
                characteristics["id_columns"].append(col)
            
            # Text detection (high average string length)
            if dtype == 'object' and n_unique > 10:
                avg_length = data[col].astype(str).str.len().mean()
                if avg_length > 50:
                    characteristics["has_text"] = True
            
            # Geo detection (simple heuristic)
            if any(geo_term in col.lower() for geo_term in ['lat', 'lon', 'geo', 'location', 'city', 'country', 'zip']):
                characteristics["has_geo"] = True
        
        return characteristics
    
    def _identify_target(
        self, 
        data: pd.DataFrame, 
        context: AnalysisContext
    ) -> Dict[str, Any]:
        """Identify and analyze target variable"""
        target_info = {
            "target_column": None,
            "target_type": None,
            "is_binary": False,
            "is_multiclass": False,
            "is_regression": False,
            "n_classes": 0,
            "class_balance": None
        }
        
        target_col = context.target_variable
        
        if target_col and target_col in data.columns:
            target_info["target_column"] = target_col
            target_data = data[target_col]
            
            # Determine target type
            if pd.api.types.is_numeric_dtype(target_data):
                n_unique = target_data.nunique()
                
                if n_unique == 2:
                    target_info["target_type"] = "binary_classification"
                    target_info["is_binary"] = True
                    target_info["n_classes"] = 2
                elif n_unique < 20:
                    target_info["target_type"] = "multiclass_classification"
                    target_info["is_multiclass"] = True
                    target_info["n_classes"] = n_unique
                else:
                    target_info["target_type"] = "regression"
                    target_info["is_regression"] = True
                
                # Class balance for classification
                if target_info["is_binary"] or target_info["is_multiclass"]:
                    value_counts = target_data.value_counts(normalize=True)
                    target_info["class_balance"] = value_counts.to_dict()
            
            else:
                # Categorical target
                n_unique = target_data.nunique()
                if n_unique == 2:
                    target_info["target_type"] = "binary_classification"
                    target_info["is_binary"] = True
                else:
                    target_info["target_type"] = "multiclass_classification"
                    target_info["is_multiclass"] = True
                
                target_info["n_classes"] = n_unique
                value_counts = target_data.value_counts(normalize=True)
                target_info["class_balance"] = value_counts.to_dict()
        
        return target_info
    
    def _prioritize_features(
        self,
        data: pd.DataFrame,
        context: AnalysisContext,
        target_info: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Prioritize features for analysis based on business context and data properties
        """
        feature_scores = []
        
        for col in data.columns:
            # Skip target variable
            if col == target_info.get("target_column"):
                continue
            
            score = 0
            reasons = []
            
            # Business priority
            if col in context.feature_priorities:
                priority_idx = context.feature_priorities.index(col)
                score += (len(context.feature_priorities) - priority_idx) * 10
                reasons.append("business_priority")
            
            # KPI indicator
            if col in context.kpis:
                score += 15
                reasons.append("kpi")
            
            # Data quality (less missing = higher priority)
            missing_pct = data[col].isna().sum() / len(data)
            score += (1 - missing_pct) * 5
            
            # Variance (features with variance are more interesting)
            if pd.api.types.is_numeric_dtype(data[col]):
                try:
                    std = data[col].std()
                    if std > 0:
                        score += 3
                        reasons.append("has_variance")
                except:
                    pass
            
            # Cardinality (moderate cardinality is good)
            n_unique = data[col].nunique()
            if 2 < n_unique < 50:
                score += 5
                reasons.append("good_cardinality")
            
            feature_scores.append({
                "feature": col,
                "priority_score": score,
                "reasons": reasons,
                "dtype": str(data[col].dtype),
                "missing_pct": missing_pct,
                "n_unique": n_unique
            })
        
        # Sort by priority score
        feature_scores.sort(key=lambda x: x["priority_score"], reverse=True)
        
        return feature_scores
    
    def _create_analysis_roadmap(
        self,
        data_characteristics: Dict,
        target_info: Dict,
        feature_priorities: List[Dict]
    ) -> Dict[str, Any]:
        """Create a roadmap for analysis based on data characteristics"""
        roadmap = {
            "recommended_analyses": [],
            "focus_areas": [],
            "special_considerations": []
        }
        
        # Always recommend univariate
        roadmap["recommended_analyses"].append("univariate")
        
        # Bivariate if we have a target
        if target_info.get("target_column"):
            roadmap["recommended_analyses"].append("bivariate")
            roadmap["focus_areas"].append(f"feature_vs_target ({target_info['target_type']})")
        
        # Multivariate for correlation analysis
        if data_characteristics["has_numeric"]:
            roadmap["recommended_analyses"].append("multivariate")
            roadmap["focus_areas"].append("correlation_analysis")
        
        # Time series
        if data_characteristics["has_time_series"]:
            roadmap["recommended_analyses"].append("time_series")
            roadmap["focus_areas"].append("temporal_patterns")
        
        # Clustering if enough numeric features
        n_numeric = sum(1 for f in feature_priorities if 'int' in f['dtype'] or 'float' in f['dtype'])
        if n_numeric >= 3:
            roadmap["recommended_analyses"].append("clustering")
        
        # Special considerations
        if data_characteristics["high_cardinality_columns"]:
            roadmap["special_considerations"].append(
                f"High cardinality columns detected: {data_characteristics['high_cardinality_columns'][:3]}"
            )
        
        if target_info.get("class_balance"):
            imbalance = max(target_info["class_balance"].values()) / min(target_info["class_balance"].values())
            if imbalance > 3:
                roadmap["special_considerations"].append("Class imbalance detected in target variable")
        
        return roadmap
    
    def _log_summary(self, result: Dict[str, Any]):
        """Log summary of context processing"""
        self.log_info("\n--- Context Processing Summary ---")
        self.log_info(f"Domain: {result['context'].domain}")
        self.log_info(f"Project Goal: {result['context'].project_goal}")
        
        if result['target_info']['target_column']:
            self.log_info(f"Target Variable: {result['target_info']['target_column']} ({result['target_info']['target_type']})")
        
        self.log_info(f"Dataset: {result['metadata']['n_rows']} rows × {result['metadata']['n_columns']} columns")
        self.log_info(f"Memory Usage: {result['metadata']['memory_usage_mb']:.2f} MB")
        
        self.log_info("\nTop 5 Priority Features:")
        for i, feat in enumerate(result['feature_priorities'][:5], 1):
            self.log_info(f"  {i}. {feat['feature']} (score: {feat['priority_score']:.1f})")
        
        self.log_info("\nRecommended Analyses:")
        for analysis in result['analysis_roadmap']['recommended_analyses']:
            self.log_info(f"  - {analysis}")
