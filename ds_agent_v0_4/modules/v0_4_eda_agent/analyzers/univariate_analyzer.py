"""
Univariate Analyzer - Single variable analysis
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from .base_analyzer import BaseAnalyzer
from ..config.eda_config import AnalysisResult


class UnivariateAnalyzer(BaseAnalyzer):
    """
    Performs comprehensive univariate analysis on each feature.
    
    Analyzes:
    - Numeric: distribution, outliers, skewness, kurtosis
    - Categorical: value counts, entropy, mode
    """
    
    def __init__(self, config):
        super().__init__(name="UnivariateAnalyzer", config=config)
    
    def execute(
        self, 
        data: pd.DataFrame,
        context: Dict[str, Any]
    ) -> AnalysisResult:
        """
        Execute univariate analysis
        
        Args:
            data: Input DataFrame
            context: Analysis context from ContextAgent
            
        Returns:
            AnalysisResult with univariate statistics
        """
        self.log_info("Running univariate analysis...")
        
        results = {
            "numeric_features": {},
            "categorical_features": {},
            "summary_stats": {}
        }
        
        insights = []
        warnings_list = []
        
        # Get feature priorities
        feature_priorities = context.get("feature_priorities", [])
        priority_features = [f["feature"] for f in feature_priorities[:20]]  # Top 20
        
        # Analyze numeric features
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in priority_features or len(priority_features) == 0:
                analysis = self._analyze_numeric(data[col], col)
                results["numeric_features"][col] = analysis
                
                # Generate insights
                insights.extend(self._generate_numeric_insights(col, analysis))
                warnings_list.extend(analysis.get("warnings", []))
        
        # Analyze categorical features
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if col in priority_features or len(priority_features) == 0:
                analysis = self._analyze_categorical(data[col], col)
                results["categorical_features"][col] = analysis
                
                # Generate insights
                insights.extend(self._generate_categorical_insights(col, analysis))
                warnings_list.extend(analysis.get("warnings", []))
        
        # Summary statistics
        results["summary_stats"] = {
            "n_numeric": len(results["numeric_features"]),
            "n_categorical": len(results["categorical_features"]),
            "n_insights": len(insights)
        }
        
        self.log_info(f"Analyzed {len(results['numeric_features'])} numeric and {len(results['categorical_features'])} categorical features")
        
        return AnalysisResult(
            analyzer_name="UnivariateAnalyzer",
            analysis_type="univariate",
            results=results,
            insights=insights,
            warnings=warnings_list,
            metadata={"n_features_analyzed": len(results["numeric_features"]) + len(results["categorical_features"])}
        )
    
    def _analyze_numeric(self, series: pd.Series, col_name: str) -> Dict[str, Any]:
        """Analyze numeric feature"""
        analysis = {
            "column": col_name,
            "dtype": str(series.dtype),
            "warnings": []
        }
        
        # Basic statistics
        analysis["count"] = series.count()
        analysis["missing"] = series.isna().sum()
        analysis["missing_pct"] = (series.isna().sum() / len(series)) * 100
        
        # Only calculate stats on non-null values
        clean_series = series.dropna()
        
        if len(clean_series) > 0:
            analysis["mean"] = float(clean_series.mean())
            analysis["median"] = float(clean_series.median())
            analysis["std"] = float(clean_series.std())
            analysis["min"] = float(clean_series.min())
            analysis["max"] = float(clean_series.max())
            analysis["q25"] = float(clean_series.quantile(0.25))
            analysis["q75"] = float(clean_series.quantile(0.75))
            
            # Distribution characteristics
            analysis["skewness"] = float(clean_series.skew())
            analysis["kurtosis"] = float(clean_series.kurtosis())
            
            # Outlier detection (IQR method)
            q1 = analysis["q25"]
            q3 = analysis["q75"]
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = clean_series[(clean_series < lower_bound) | (clean_series > upper_bound)]
            analysis["n_outliers"] = len(outliers)
            analysis["outlier_pct"] = (len(outliers) / len(clean_series)) * 100
            
            # Z-score outliers
            z_scores = np.abs(stats.zscore(clean_series))
            z_outliers = clean_series[z_scores > self.config.outlier_std_threshold]
            analysis["n_outliers_zscore"] = len(z_outliers)
            
            # Normality test (Shapiro-Wilk for small samples, Anderson-Darling for large)
            if len(clean_series) < 5000:
                try:
                    stat, p_value = stats.shapiro(clean_series)
                    analysis["normality_test"] = "shapiro"
                    analysis["normality_p_value"] = float(p_value)
                    analysis["is_normal"] = p_value > 0.05
                except:
                    analysis["is_normal"] = None
            
            # Warnings
            if analysis["missing_pct"] > 30:
                analysis["warnings"].append(f"High missing rate: {analysis['missing_pct']:.1f}%")
            
            if analysis["outlier_pct"] > 10:
                analysis["warnings"].append(f"High outlier rate: {analysis['outlier_pct']:.1f}%")
            
            if abs(analysis["skewness"]) > 2:
                analysis["warnings"].append(f"Highly skewed distribution (skewness: {analysis['skewness']:.2f})")
        
        return analysis
    
    def _analyze_categorical(self, series: pd.Series, col_name: str) -> Dict[str, Any]:
        """Analyze categorical feature"""
        analysis = {
            "column": col_name,
            "dtype": str(series.dtype),
            "warnings": []
        }
        
        # Basic statistics
        analysis["count"] = series.count()
        analysis["missing"] = series.isna().sum()
        analysis["missing_pct"] = (series.isna().sum() / len(series)) * 100
        analysis["n_unique"] = series.nunique()
        
        # Value counts
        value_counts = series.value_counts()
        analysis["top_values"] = value_counts.head(10).to_dict()
        
        # Mode
        if len(value_counts) > 0:
            analysis["mode"] = value_counts.index[0]
            analysis["mode_count"] = int(value_counts.iloc[0])
            analysis["mode_pct"] = (value_counts.iloc[0] / series.count()) * 100
        
        # Entropy (measure of diversity)
        if len(value_counts) > 1:
            probabilities = value_counts / value_counts.sum()
            analysis["entropy"] = float(-np.sum(probabilities * np.log2(probabilities)))
        else:
            analysis["entropy"] = 0.0
        
        # Cardinality assessment
        cardinality_ratio = analysis["n_unique"] / len(series)
        analysis["cardinality_ratio"] = cardinality_ratio
        
        if cardinality_ratio < 0.01:
            analysis["cardinality_type"] = "low"
        elif cardinality_ratio < 0.5:
            analysis["cardinality_type"] = "medium"
        else:
            analysis["cardinality_type"] = "high"
        
        # Warnings
        if analysis["missing_pct"] > 30:
            analysis["warnings"].append(f"High missing rate: {analysis['missing_pct']:.1f}%")
        
        if analysis["n_unique"] > self.config.cardinality_threshold:
            analysis["warnings"].append(f"High cardinality: {analysis['n_unique']} unique values")
        
        if analysis["mode_pct"] > 90:
            analysis["warnings"].append(f"Dominant category: {analysis['mode']} ({analysis['mode_pct']:.1f}%)")
        
        if cardinality_ratio > 0.95:
            analysis["warnings"].append("Possibly an ID column (very high cardinality)")
        
        return analysis
    
    def _generate_numeric_insights(self, col: str, analysis: Dict) -> List[str]:
        """Generate insights for numeric feature"""
        insights = []
        
        # Skewness insight
        if abs(analysis.get("skewness", 0)) > 1:
            direction = "right" if analysis["skewness"] > 0 else "left"
            insights.append(
                f"{col}: Distribution is {direction}-skewed (skewness={analysis['skewness']:.2f}), "
                f"consider transformation"
            )
        
        # Outlier insight
        if analysis.get("outlier_pct", 0) > 5:
            insights.append(
                f"{col}: Contains {analysis['n_outliers']} outliers ({analysis['outlier_pct']:.1f}% of data)"
            )
        
        # Range insight
        if "min" in analysis and "max" in analysis:
            range_val = analysis["max"] - analysis["min"]
            if range_val > 0:
                cv = analysis.get("std", 0) / abs(analysis.get("mean", 1)) if analysis.get("mean", 1) != 0 else 0
                if cv > 1:
                    insights.append(
                        f"{col}: High variability (CV={cv:.2f}), range=[{analysis['min']:.2f}, {analysis['max']:.2f}]"
                    )
        
        return insights
    
    def _generate_categorical_insights(self, col: str, analysis: Dict) -> List[str]:
        """Generate insights for categorical feature"""
        insights = []
        
        # Dominant category
        if analysis.get("mode_pct", 0) > 80:
            insights.append(
                f"{col}: Dominated by '{analysis['mode']}' ({analysis['mode_pct']:.1f}% of values)"
            )
        
        # High cardinality
        if analysis.get("cardinality_type") == "high":
            insights.append(
                f"{col}: High cardinality ({analysis['n_unique']} unique values), "
                f"may need grouping or encoding strategy"
            )
        
        # Low entropy (lack of diversity)
        if analysis.get("entropy", 1) < 1:
            insights.append(
                f"{col}: Low diversity (entropy={analysis['entropy']:.2f}), "
                f"limited information content"
            )
        
        return insights
