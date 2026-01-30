"""
Hypothesis Generator Agent - Uses LLM to generate analysis hypotheses
"""
from typing import Dict, Any, List
from ..core.base_agent import BaseAgent
from ..config.eda_config import AnalysisResult
from ..utils.llm_client import get_llm_client


class HypothesisGeneratorAgent(BaseAgent):
    """
    Generates testable hypotheses based on initial analysis results.
    Uses LLM to propose next questions and drill-down analyses.
    """
    
    def __init__(self):
        super().__init__(name="HypothesisGeneratorAgent")
        self.llm_client = get_llm_client()
    
    def execute(self, data: Dict[str, Any], context: Dict[str, Any] = None) -> AnalysisResult:
        """
        Generate hypotheses for further investigation
        
        Args:
            data: Dictionary with analysis results
            context: Additional context
            
        Returns:
            AnalysisResult with generated hypotheses
        """
        self.log_info("Generating hypotheses...")
        
        # Prepare inputs for LLM
        dataset_summary = self._prepare_dataset_summary(data)
        business_context = self._prepare_business_context(data.get("context", {}))
        current_findings = self._prepare_findings(data)
        
        # Generate hypotheses using LLM
        hypotheses = self.llm_client.generate_from_template(
            template_name="hypothesis_generation",
            template_vars={
                "dataset_summary": dataset_summary,
                "business_context": business_context,
                "current_findings": current_findings,
                "project_goal": getattr(data.get("context", {}).get("context", {}), "project_goal", "analysis")
            }
        )
        
        # Parse hypotheses
        hypothesis_list = self._parse_hypotheses(hypotheses)
        
        self.log_info(f"Generated {len(hypothesis_list)} hypotheses")
        
        return AnalysisResult(
            analyzer_name="HypothesisGeneratorAgent",
            analysis_type="hypothesis_generation",
            results={"hypotheses": hypothesis_list},
            insights=hypothesis_list,
            metadata={"n_hypotheses": len(hypothesis_list)}
        )
    
    def _prepare_dataset_summary(self, data: Dict) -> str:
        """Prepare dataset summary for LLM"""
        profile = data.get("profile", {})
        return f"""
Dataset: {profile.get('dataset_shape', {}).get('rows', 'N/A')} rows, {profile.get('dataset_shape', {}).get('columns', 'N/A')} columns
Features: numeric and categorical
Quality: {len(profile.get('quality_flags', []))} quality issues identified
"""
    
    def _prepare_business_context(self, context: Dict) -> str:
        """Prepare business context for LLM"""
        ctx = context.get("context", {})
        return f"""
Domain: {getattr(ctx, 'domain', 'general')}
Goal: {getattr(ctx, 'project_goal', 'exploratory analysis')}
Target: {getattr(ctx, 'target_variable', 'none')}
"""
    
    def _prepare_findings(self, data: Dict) -> str:
        """Prepare current findings summary"""
        findings = []
        
        # Extract key insights from univariate
        univariate = data.get("univariate")
        if univariate and hasattr(univariate, 'insights'):
            findings.extend(univariate.insights[:3])
        
        # Extract key insights from bivariate
        bivariate = data.get("bivariate")
        if bivariate and hasattr(bivariate, 'insights'):
            findings.extend(bivariate.insights[:3])
        
        return "\n".join(f"- {f}" for f in findings[:5]) if findings else "Initial analysis in progress"
    
    def _parse_hypotheses(self, llm_output: str) -> List[str]:
        """Parse LLM output into list of hypotheses"""
        if isinstance(llm_output, list):
            return llm_output
        
        # Parse text output
        lines = llm_output.strip().split('\n')
        hypotheses = []
        
        for line in lines:
            line = line.strip()
            # Remove numbering and markers
            for prefix in ['- ', '* ', '• ']:
                if line.startswith(prefix):
                    line = line[len(prefix):]
            if line and line[0].isdigit() and '. ' in line[:5]:
                line = line.split('. ', 1)[1] if '. ' in line else line
            
            if line and len(line) > 10:
                hypotheses.append(line)
        
        return hypotheses[:10]  # Limit to 10 hypotheses
