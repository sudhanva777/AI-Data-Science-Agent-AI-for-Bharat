"""
Bivariate Analyzer - Two variable relationships
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from scipy import stats
from scipy.stats import chi2_contingency, pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

from .base_analyzer import BaseAnalyzer
from ..config.eda_config import AnalysisResult


class BivariateAnalyzer(BaseAnalyzer):
    """
    Performs bivariate analysis on feature pairs.
    
    Analyzes:
    - Numeric-Numeric: correlation, scatter relationships
    - Numeric-Categorical: group statistics, ANOVA
    - Categorical-Categorical: chi-square, association
    - Feature vs Target: specialized target analysis
    """
    
    def __init__(self, config):
        super().__init__(name="BivariateAnalyzer", config=config)
    
    def execute(
        self, 
        data: pd.DataFrame,
        context: Dict[str, Any]
    ) -> AnalysisResult:
        """
        Execute bivariate analysis
        
        Args:
            data: Input DataFrame
            context: Analysis context
            
        Returns:
            AnalysisResult with bivariate statistics
        """
        self.log_info("Running bivariate analysis...")
        
        results = {
            "correlations": {},
            "feature_vs_target": {},
            "top_correlations": [],
            "statistical_tests": {}
        }
        
        insights = []
        warnings_list = []
        
        # Get target variable
        target_info = context.get("target_info", {})
        target_col = target_info.get("target_column")
        
        # 1. Correlation analysis (numeric-numeric)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols = [c for c in numeric_cols if c != target_col]
        
        if len(numeric_cols) >= 2:
            self.log_info(f"Analyzing correlations among {len(numeric_cols)} numeric features...")
            corr_results = self._analyze_correlations(data[numeric_cols])
            results["correlations"] = corr_results
            
            # Extract insights
            insights.extend(self._generate_correlation_insights(corr_results))
        
        # 2. Feature vs Target analysis
        if target_col and target_col in data.columns:
            self.log_info(f"Analyzing features vs target '{target_col}'...")
            target_results = self._analyze_vs_target(
                data, 
                target_col, 
                target_info
            )
            results["feature_vs_target"] = target_results
            
            # Extract insights
            insights.extend(self._generate_target_insights(target_results, target_col))
        
        # 3. Statistical significance tests
        if target_col:
            sig_tests = self._run_significance_tests(data, target_col, target_info)
            results["statistical_tests"] = sig_tests
        
        # Summary
        results["summary"] = {
            "n_correlations": len(results.get("correlations", {}).get("pairs", [])),
            "n_features_analyzed": len(results.get("feature_vs_target", {})),
            "n_significant_relationships": sum(
                1 for v in results.get("feature_vs_target", {}).values() 
                if v.get("is_significant", False)
            )
        }
        
        self.log_info(f"Found {results['summary']['n_significant_relationships']} significant relationships")
        
        return AnalysisResult(
            analyzer_name="BivariateAnalyzer",
            analysis_type="bivariate",
            results=results,
            insights=insights,
            warnings=warnings_list,
            metadata=results["summary"]
        )
    
    def _analyze_correlations(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze correlations between numeric features"""
        # Pearson correlation
        corr_matrix = data.corr(method='pearson')
        
        # Spearman correlation (for non-linear relationships)
        spearman_matrix = data.corr(method='spearman')
        
        # Extract significant correlations
        pairs = []
        n_features = len(corr_matrix)
        
        for i in range(n_features):
            for j in range(i+1, n_features):
                feat1 = corr_matrix.index[i]
                feat2 = corr_matrix.columns[j]
                pearson_corr = corr_matrix.iloc[i, j]
                spearman_corr = spearman_matrix.iloc[i, j]
                
                # Only include if correlation is above threshold
                if abs(pearson_corr) > self.config.correlation_threshold:
                    pairs.append({
                        "feature1": feat1,
                        "feature2": feat2,
                        "pearson_correlation": float(pearson_corr),
                        "spearman_correlation": float(spearman_corr),
                        "strength": self._correlation_strength(pearson_corr),
                        "is_strong": abs(pearson_corr) > 0.7,
                        "is_very_strong": abs(pearson_corr) > 0.9
                    })
        
        # Sort by absolute correlation
        pairs.sort(key=lambda x: abs(x["pearson_correlation"]), reverse=True)
        
        return {
            "correlation_matrix": corr_matrix.to_dict(),
            "pairs": pairs,
            "top_10_pairs": pairs[:10] if pairs else []
        }
    
    def _analyze_vs_target(
        self,
        data: pd.DataFrame,
        target_col: str,
        target_info: Dict
    ) -> Dict[str, Any]:
        """Analyze each feature against target variable"""
        results = {}
        
        target_data = data[target_col]
        is_classification = target_info.get("is_binary") or target_info.get("is_multiclass")
        
        for col in data.columns:
            if col == target_col:
                continue
            
            feature_data = data[col]
            
            # Numeric feature
            if pd.api.types.is_numeric_dtype(feature_data):
                if is_classification:
                    # Numeric feature vs categorical target
                    analysis = self._numeric_vs_categorical(
                        feature_data, target_data, col, target_col
                    )
                else:
                    # Numeric vs numeric (regression)
                    analysis = self._numeric_vs_numeric(
                        feature_data, target_data, col, target_col
                    )
            
            # Categorical feature
            else:
                if is_classification:
                    # Categorical vs categorical
                    analysis = self._categorical_vs_categorical(
                        feature_data, target_data, col, target_col
                    )
                else:
                    # Categorical vs numeric
                    analysis = self._categorical_vs_numeric(
                        feature_data, target_data, col, target_col
                    )
            
            results[col] = analysis
        
        return results
    
    def _numeric_vs_numeric(
        self, 
        feature: pd.Series, 
        target: pd.Series,
        feat_name: str,
        target_name: str
    ) -> Dict[str, Any]:
        """Analyze numeric feature vs numeric target"""
        # Remove missing values
        valid_idx = feature.notna() & target.notna()
        feat_clean = feature[valid_idx]
        target_clean = target[valid_idx]
        
        if len(feat_clean) < 3:
            return {"error": "Insufficient data"}
        
        # Pearson correlation
        pearson_corr, pearson_p = pearsonr(feat_clean, target_clean)
        
        # Spearman correlation
        spearman_corr, spearman_p = spearmanr(feat_clean, target_clean)
        
        return {
            "feature": feat_name,
            "target": target_name,
            "relationship_type": "numeric_vs_numeric",
            "pearson_correlation": float(pearson_corr),
            "pearson_p_value": float(pearson_p),
            "spearman_correlation": float(spearman_corr),
            "spearman_p_value": float(spearman_p),
            "is_significant": pearson_p < 0.05,
            "strength": self._correlation_strength(pearson_corr)
        }
    
    def _numeric_vs_categorical(
        self,
        feature: pd.Series,
        target: pd.Series,
        feat_name: str,
        target_name: str
    ) -> Dict[str, Any]:
        """Analyze numeric feature vs categorical target"""
        # Group statistics
        groups = feature.groupby(target)
        
        group_stats = {}
        for name, group in groups:
            group_stats[str(name)] = {
                "mean": float(group.mean()),
                "median": float(group.median()),
                "std": float(group.std()),
                "count": int(group.count())
            }
        
        # ANOVA test (if more than 2 groups)
        unique_targets = target.nunique()
        if unique_targets >= 2:
            groups_list = [feature[target == val].dropna() for val in target.unique()]
            # Remove empty groups
            groups_list = [g for g in groups_list if len(g) > 0]
            
            if len(groups_list) >= 2:
                try:
                    f_stat, p_value = stats.f_oneway(*groups_list)
                    anova_result = {
                        "f_statistic": float(f_stat),
                        "p_value": float(p_value),
                        "is_significant": p_value < 0.05
                    }
                except:
                    anova_result = {"error": "ANOVA failed"}
            else:
                anova_result = {"error": "Insufficient groups"}
        else:
            anova_result = {"error": "Only one group"}
        
        return {
            "feature": feat_name,
            "target": target_name,
            "relationship_type": "numeric_vs_categorical",
            "group_statistics": group_stats,
            "anova": anova_result,
            "is_significant": anova_result.get("is_significant", False)
        }
    
    def _categorical_vs_categorical(
        self,
        feature: pd.Series,
        target: pd.Series,
        feat_name: str,
        target_name: str
    ) -> Dict[str, Any]:
        """Analyze categorical feature vs categorical target"""
        # Contingency table
        contingency = pd.crosstab(feature, target)
        
        # Chi-square test
        try:
            chi2, p_value, dof, expected = chi2_contingency(contingency)
            
            # Cramér's V (effect size)
            n = contingency.sum().sum()
            min_dim = min(contingency.shape[0], contingency.shape[1]) - 1
            cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
            
            chi_result = {
                "chi2_statistic": float(chi2),
                "p_value": float(p_value),
                "degrees_of_freedom": int(dof),
                "cramers_v": float(cramers_v),
                "is_significant": p_value < 0.05,
                "association_strength": self._cramers_v_strength(cramers_v)
            }
        except:
            chi_result = {"error": "Chi-square test failed"}
        
        return {
            "feature": feat_name,
            "target": target_name,
            "relationship_type": "categorical_vs_categorical",
            "contingency_table": contingency.to_dict(),
            "chi_square": chi_result,
            "is_significant": chi_result.get("is_significant", False)
        }
    
    def _categorical_vs_numeric(
        self,
        feature: pd.Series,
        target: pd.Series,
        feat_name: str,
        target_name: str
    ) -> Dict[str, Any]:
        """Analyze categorical feature vs numeric target (inverse of numeric vs categorical)"""
        return self._numeric_vs_categorical(target, feature, target_name, feat_name)
    
    def _run_significance_tests(
        self,
        data: pd.DataFrame,
        target_col: str,
        target_info: Dict
    ) -> Dict[str, Any]:
        """Run various statistical significance tests"""
        tests = {}
        
        # T-test for binary classification
        if target_info.get("is_binary"):
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            target_values = data[target_col].unique()[:2]
            
            for col in numeric_cols:
                if col != target_col:
                    group1 = data[data[target_col] == target_values[0]][col].dropna()
                    group2 = data[data[target_col] == target_values[1]][col].dropna()
                    
                    if len(group1) > 0 and len(group2) > 0:
                        try:
                            t_stat, p_value = stats.ttest_ind(group1, group2)
                            tests[col] = {
                                "test": "t-test",
                                "t_statistic": float(t_stat),
                                "p_value": float(p_value),
                                "is_significant": p_value < 0.05
                            }
                        except:
                            pass
        
        return tests
    
    def _correlation_strength(self, corr: float) -> str:
        """Classify correlation strength"""
        abs_corr = abs(corr)
        if abs_corr >= 0.9:
            return "very_strong"
        elif abs_corr >= 0.7:
            return "strong"
        elif abs_corr >= 0.5:
            return "moderate"
        elif abs_corr >= 0.3:
            return "weak"
        else:
            return "very_weak"
    
    def _cramers_v_strength(self, v: float) -> str:
        """Classify Cramér's V strength"""
        if v >= 0.25:
            return "strong"
        elif v >= 0.15:
            return "moderate"
        elif v >= 0.05:
            return "weak"
        else:
            return "very_weak"
    
    def _generate_correlation_insights(self, corr_results: Dict) -> List[str]:
        """Generate insights from correlation analysis"""
        insights = []
        
        pairs = corr_results.get("pairs", [])
        
        # Very strong correlations
        very_strong = [p for p in pairs if p.get("is_very_strong", False)]
        if very_strong:
            for pair in very_strong[:3]:  # Top 3
                insights.append(
                    f"Very strong correlation between {pair['feature1']} and {pair['feature2']} "
                    f"(r={pair['pearson_correlation']:.3f}) - possible multicollinearity"
                )
        
        # Strong correlations
        strong = [p for p in pairs if p.get("is_strong", False) and not p.get("is_very_strong", False)]
        if strong:
            insights.append(
                f"Found {len(strong)} strong correlations (|r| > 0.7) that may indicate feature redundancy"
            )
        
        return insights
    
    def _generate_target_insights(self, target_results: Dict, target_col: str) -> List[str]:
        """Generate insights from target analysis"""
        insights = []
        
        # Find most significant features
        significant_features = [
            (feat, info) for feat, info in target_results.items()
            if info.get("is_significant", False)
        ]
        
        if significant_features:
            # Sort by correlation/association strength
            def get_strength_score(item):
                feat, info = item
                if "pearson_correlation" in info:
                    return abs(info["pearson_correlation"])
                elif "cramers_v" in info.get("chi_square", {}):
                    return info["chi_square"]["cramers_v"]
                return 0
            
            significant_features.sort(key=get_strength_score, reverse=True)
            
            insights.append(
                f"Found {len(significant_features)} features with significant relationship to {target_col}"
            )
            
            # Highlight top features
            for feat, info in significant_features[:3]:
                if "pearson_correlation" in info:
                    insights.append(
                        f"{feat} shows {info['strength']} correlation with {target_col} "
                        f"(r={info['pearson_correlation']:.3f}, p={info['pearson_p_value']:.4f})"
                    )
                elif "anova" in info and "f_statistic" in info["anova"]:
                    insights.append(
                        f"{feat} shows significant difference across {target_col} groups "
                        f"(F={info['anova']['f_statistic']:.2f}, p={info['anova']['p_value']:.4f})"
                    )
        
        return insights
