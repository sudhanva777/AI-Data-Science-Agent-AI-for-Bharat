"""
Insight Narrator Agent - Converts statistical findings to human narratives using LLM
"""
from typing import Dict, Any, List
from ..core.base_agent import BaseAgent
from ..config.eda_config import AnalysisResult
from ..utils.llm_client import get_llm_client
from ..config.llm_config import LLMConfig


class InsightNarratorAgent(BaseAgent):
    """
    Generates narrative insights from statistical findings using LLM.
    
    Converts technical statistical results into clear, actionable business insights.
    """
    
    def __init__(self, llm_config: LLMConfig = None):
        super().__init__(name="InsightNarratorAgent")
        self.llm_client = get_llm_client(llm_config)
        self.llm_available = self.llm_client.check_available()
        
        if not self.llm_available:
            self.log_warning("LLM not available - using fallback narrative generation")
    
    def execute(self, data: Dict[str, Any], context: Dict[str, Any] = None) -> AnalysisResult:
        """
        Generate narrative insights
        
        Args:
            data: Dictionary with analysis results from various analyzers
            context: Analysis context
            
        Returns:
            AnalysisResult with narrative insights
        """
        self.log_info("Generating narrative insights...")
        
        insights = []
        
        # Extract analysis results
        context_info = data.get("context", {})
        univariate = data.get("univariate")
        bivariate = data.get("bivariate")
        multivariate = data.get("multivariate")
        specialized = data.get("specialized", {})
        
        # Generate insights for each analysis type
        if univariate:
            insights.extend(self._narrate_univariate(univariate, context_info))
        
        if bivariate:
            insights.extend(self._narrate_bivariate(bivariate, context_info))
        
        if multivariate:
            insights.extend(self._narrate_multivariate(multivariate, context_info))
        
        for spec_type, spec_results in specialized.items():
            insights.extend(self._narrate_specialized(spec_type, spec_results, context_info))
        
        self.log_info(f"Generated {len(insights)} narrative insights")
        
        return AnalysisResult(
            analyzer_name="InsightNarratorAgent",
            analysis_type="narrative_generation",
            results={"insights": insights},
            insights=[],
            metadata={"n_insights": len(insights), "llm_available": self.llm_available}
        )
    
    def _narrate_univariate(
        self, 
        univariate_results: AnalysisResult, 
        context: Dict
    ) -> List[Dict[str, str]]:
        """Generate narratives for univariate findings"""
        insights = []
        
        results = univariate_results.results
        
        # Narrate key numeric findings
        for feat, analysis in list(results.get("numeric_features", {}).items())[:5]:
            if analysis.get("warnings"):
                narrative = self._generate_narrative(
                    finding_type="univariate_numeric",
                    statistical_result=analysis,
                    feature_name=feat,
                    context=context
                )
                
                insights.append({
                    "feature": feat,
                    "type": "univariate_numeric",
                    "narrative": narrative,
                    "priority": "medium" if len(analysis.get("warnings", [])) > 1 else "low"
                })
        
        # Narrate key categorical findings
        for feat, analysis in list(results.get("categorical_features", {}).items())[:5]:
            if analysis.get("warnings") or analysis.get("cardinality_type") == "high":
                narrative = self._generate_narrative(
                    finding_type="univariate_categorical",
                    statistical_result=analysis,
                    feature_name=feat,
                    context=context
                )
                
                insights.append({
                    "feature": feat,
                    "type": "univariate_categorical",
                    "narrative": narrative,
                    "priority": "medium"
                })
        
        return insights
    
    def _narrate_bivariate(
        self, 
        bivariate_results: AnalysisResult,
        context: Dict
    ) -> List[Dict[str, str]]:
        """Generate narratives for bivariate findings"""
        insights = []
        
        results = bivariate_results.results
        
        # Strong correlations
        top_correlations = results.get("correlations", {}).get("top_10_pairs", [])
        for corr in top_correlations[:3]:
            narrative = self._generate_narrative(
                finding_type="correlation",
                statistical_result=corr,
                context=context
            )
            
            insights.append({
                "feature": f"{corr['feature1']} vs {corr['feature2']}",
                "type": "correlation",
                "narrative": narrative,
                "priority": "high" if corr.get("is_very_strong") else "medium"
            })
        
        # Significant target relationships
        target_results = results.get("feature_vs_target", {})
        significant = [
            (feat, info) for feat, info in target_results.items()
            if info.get("is_significant", False)
        ]
        
        for feat, info in significant[:3]:
            narrative = self._generate_narrative(
                finding_type="target_relationship",
                statistical_result=info,
                feature_name=feat,
                context=context
            )
            
            insights.append({
                "feature": feat,
                "type": "target_relationship",
                "narrative": narrative,
                "priority": "high"
            })
        
        return insights
    
    def _narrate_multivariate(
        self,
        multivariate_results: AnalysisResult,
        context: Dict
    ) -> List[Dict[str, str]]:
        """Generate narratives for multivariate findings"""
        insights = []
        
        results = multivariate_results.results
        
        # PCA insights
        if "pca" in results:
            pca_info = results["pca"]
            narrative = self._generate_narrative(
                finding_type="pca",
                statistical_result=pca_info,
                context=context
            )
            
            insights.append({
                "feature": "PCA Analysis",
                "type": "dimensionality",
                "narrative": narrative,
                "priority": "medium"
            })
        
        # Clustering insights
        if "clustering" in results:
            cluster_info = results["clustering"]
            narrative = self._generate_narrative(
                finding_type="clustering",
                statistical_result=cluster_info,
                context=context
            )
            
            insights.append({
                "feature": "Cluster Analysis",
                "type": "clustering",
                "narrative": narrative,
                "priority": "medium"
            })
        
        return insights
    
    def _narrate_specialized(
        self,
        analysis_type: str,
        results: AnalysisResult,
        context: Dict
    ) -> List[Dict[str, str]]:
        """Generate narratives for specialized analyses"""
        insights = []
        
        if analysis_type == "time_series":
            # Extract key time series findings
            ts_results = results.results if hasattr(results, 'results') else results
            narrative = self._generate_narrative(
                finding_type="time_series",
                statistical_result=ts_results,
                context=context
            )
            
            insights.append({
                "feature": "Time Series Analysis",
                "type": "temporal",
                "narrative": narrative,
                "priority": "high"
            })
        
        return insights
    
    def _generate_narrative(
        self,
        finding_type: str,
        statistical_result: Dict,
        context: Dict,
        feature_name: str = None
    ) -> str:
        """
        Generate natural language narrative using LLM or fallback
        
        Args:
            finding_type: Type of statistical finding
            statistical_result: Dictionary with statistical results
            context: Business context
            feature_name: Name of feature being analyzed
            
        Returns:
            Natural language narrative
        """
        if self.llm_available:
            return self._generate_llm_narrative(
                finding_type, statistical_result, context, feature_name
            )
        else:
            return self._generate_fallback_narrative(
                finding_type, statistical_result, feature_name
            )
    
    def _generate_llm_narrative(
        self,
        finding_type: str,
        statistical_result: Dict,
        context: Dict,
        feature_name: str
    ) -> str:
        """Generate narrative using LLM"""
        # Format statistical result for LLM
        stat_summary = self._format_statistical_summary(finding_type, statistical_result, feature_name)
        
        # Extract context object safely
        ctx_obj = context.get('context', {})
        
        # Format business context
        business_context = f"""
Domain: {getattr(ctx_obj, 'domain', 'general')}
Project Goal: {getattr(ctx_obj, 'project_goal', 'exploratory analysis')}
Target Variable: {context.get('target_info', {}).get('target_column', 'none')}
"""
        
        # Generate using template
        narrative = self.llm_client.generate_from_template(
            template_name="insight_narration",
            template_vars={
                "statistical_result": stat_summary,
                "business_context": business_context.strip(),
                "project_goal": getattr(ctx_obj, 'project_goal', 'analysis')
            }
        )
        
        return narrative.strip()
    
    def _generate_fallback_narrative(
        self,
        finding_type: str,
        statistical_result: Dict,
        feature_name: str
    ) -> str:
        """Generate narrative without LLM (rule-based)"""
        if finding_type == "correlation":
            corr = statistical_result.get("pearson_correlation", 0)
            direction = "positive" if corr > 0 else "negative"
            strength = statistical_result.get("strength", "moderate")
            return (
                f"Strong {direction} {strength} correlation detected between "
                f"{statistical_result.get('feature1')} and {statistical_result.get('feature2')} "
                f"(r={corr:.3f}). This suggests these features are highly related and may contain "
                f"redundant information."
            )
        
        elif finding_type == "target_relationship":
            if "pearson_correlation" in statistical_result:
                corr = statistical_result["pearson_correlation"]
                return (
                    f"{feature_name} shows a correlation of {corr:.3f} with the target variable, "
                    f"indicating it may be {statistical_result.get('strength', 'moderately')} "
                    f"predictive."
                )
            else:
                return f"{feature_name} shows a significant relationship with the target variable."
        
        elif finding_type == "univariate_numeric":
            warnings = statistical_result.get("warnings", [])
            if warnings:
                return f"{feature_name}: {warnings[0]}"
            return f"{feature_name} has been analyzed for distribution properties."
        
        else:
            return f"Analysis completed for {feature_name or 'this feature'}."
    
    def _format_statistical_summary(
        self, 
        finding_type: str, 
        result: Dict,
        feature_name: str
    ) -> str:
        """Format statistical results for LLM consumption"""
        if finding_type == "correlation":
            return (
                f"Features: {result.get('feature1')} and {result.get('feature2')}\n"
                f"Pearson Correlation: {result.get('pearson_correlation', 0):.3f}\n"
                f"Strength: {result.get('strength', 'unknown')}\n"
                f"Significant: {result.get('is_significant', False)}"
            )
        
        elif finding_type == "univariate_numeric":
            return (
                f"Feature: {feature_name}\n"
                f"Mean: {result.get('mean', 'N/A')}\n"
                f"Std Dev: {result.get('std', 'N/A')}\n"
                f"Skewness: {result.get('skewness', 'N/A')}\n"
                f"Outliers: {result.get('outlier_pct', 0):.1f}%\n"
                f"Warnings: {', '.join(result.get('warnings', []))}"
            )
        
        else:
            # Generic formatting
            return str(result)
