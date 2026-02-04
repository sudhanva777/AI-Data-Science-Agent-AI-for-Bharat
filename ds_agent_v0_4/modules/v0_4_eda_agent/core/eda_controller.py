"""
EDA Controller Agent - Main Orchestrator
Coordinates all EDA agents and analyzers in the pipeline
"""
import pandas as pd
from typing import Dict, Any, Optional, List
from datetime import datetime
import json
from pathlib import Path

from .base_agent import BaseAgent
from ..config.eda_config import EDAConfig, AnalysisContext, AnalysisResult
from ..agents.context_agent import ContextAgent
from ..agents.profiling_summary_agent import ProfilingSummaryAgent
from ..agents.hypothesis_generator_agent import HypothesisGeneratorAgent
from ..agents.insight_narrator_agent import InsightNarratorAgent
from ..agents.insight_prioritizer import InsightPrioritizer
from ..analyzers.univariate_analyzer import UnivariateAnalyzer
from ..analyzers.bivariate_analyzer import BivariateAnalyzer
from ..analyzers.multivariate_analyzer import MultivariateAnalyzer
from ..analyzers.specialized.time_series_analyzer import TimeSeriesAnalyzer
from ..validators.guardrails_validator import GuardrailsValidator


class EDAControllerAgent(BaseAgent):
    """
    Main orchestrator for the EDA pipeline.
    
    Coordinates execution of all agents and analyzers in the correct sequence,
    manages state, and produces final comprehensive EDA report.
    """
    
    def __init__(self, config: Optional[EDAConfig] = None):
        """
        Initialize EDA Controller
        
        Args:
            config: EDAConfig object with pipeline settings
        """
        super().__init__(name="EDAController", config=config)
        self.eda_config = config or EDAConfig()
        
        # Initialize agents
        self.context_agent = ContextAgent()
        self.profiling_agent = ProfilingSummaryAgent()
        self.hypothesis_generator = HypothesisGeneratorAgent()
        self.insight_narrator = InsightNarratorAgent()
        self.insight_prioritizer = InsightPrioritizer()
        self.guardrails = GuardrailsValidator()
        
        # Initialize analyzers
        self.univariate_analyzer = UnivariateAnalyzer(self.eda_config)
        self.bivariate_analyzer = BivariateAnalyzer(self.eda_config)
        self.multivariate_analyzer = MultivariateAnalyzer(self.eda_config)
        self.timeseries_analyzer = TimeSeriesAnalyzer(self.eda_config)
        
        # Execution state
        self.execution_log = []
        self.all_results = {}
        
    def execute(
        self, 
        data: pd.DataFrame,
        context: Optional[AnalysisContext] = None,
        v01_profile: Optional[Dict] = None,
        v02_quality: Optional[Dict] = None,
        v03_cleaned_meta: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Execute full EDA pipeline
        
        Args:
            data: Cleaned DataFrame from v0.3
            context: Business/domain context
            v01_profile: Output from v0.1 Data Profiler
            v02_quality: Output from v0.2 Quality Gatekeeper
            v03_cleaned_meta: Metadata from v0.3 Auto Cleaner
            
        Returns:
            Comprehensive EDA report with insights, hypotheses, and visualizations
        """
        self.log_info("="*80)
        self.log_info("Starting EDA Pipeline v0.4")
        self.log_info("="*80)
        
        start_time = datetime.now()
        
        try:
            # Step 1: Process context and prioritize features
            self.log_info("\n[STEP 1] Processing Business Context...")
            context_result = self._execute_context_processing(data, context)
            
            # Step 2: Generate profiling summary (integrate v0.1-v0.3)
            self.log_info("\n[STEP 2] Generating Profiling Summary...")
            profile_summary = self._execute_profiling_summary(
                data, context_result, v01_profile, v02_quality, v03_cleaned_meta
            )
            
            # Step 3: Run univariate analysis
            self.log_info("\n[STEP 3] Running Univariate Analysis...")
            univariate_results = self._execute_univariate_analysis(data, context_result)
            
            # Step 4: Run bivariate analysis
            self.log_info("\n[STEP 4] Running Bivariate Analysis...")
            bivariate_results = self._execute_bivariate_analysis(data, context_result)
            
            # Step 5: Run multivariate analysis
            self.log_info("\n[STEP 5] Running Multivariate Analysis...")
            multivariate_results = self._execute_multivariate_analysis(data, context_result)
            
            # Step 6: Run specialized analyzers (time series, etc.)
            self.log_info("\n[STEP 6] Running Specialized Analyzers...")
            specialized_results = self._execute_specialized_analysis(data, context_result)
            
            # Step 7: Generate hypotheses
            self.log_info("\n[STEP 7] Generating Hypotheses...")
            hypotheses = self._generate_hypotheses(
                context_result, profile_summary, 
                univariate_results, bivariate_results, multivariate_results
            )
            
            # Step 8: Generate narrative insights
            self.log_info("\n[STEP 8] Generating Narrative Insights...")
            insights = self._generate_insights(
                context_result, univariate_results, bivariate_results, 
                multivariate_results, specialized_results
            )
            
            # Step 9: Prioritize insights
            self.log_info("\n[STEP 9] Prioritizing Insights...")
            prioritized_insights = self._prioritize_insights(insights, context_result)
            
            # Step 10: Run guardrails validation
            self.log_info("\n[STEP 10] Running Guardrails Validation...")
            guardrail_warnings = self._run_guardrails(
                data, bivariate_results, multivariate_results
            )
            
            # Step 11: Compile final report
            self.log_info("\n[STEP 11] Compiling Final Report...")
            final_report = self._compile_report(
                context_result=context_result,
                profile_summary=profile_summary,
                univariate_results=univariate_results,
                bivariate_results=bivariate_results,
                multivariate_results=multivariate_results,
                specialized_results=specialized_results,
                hypotheses=hypotheses,
                insights=prioritized_insights,
                warnings=guardrail_warnings,
                execution_time=(datetime.now() - start_time).total_seconds()
            )
            
            # Save report
            self._save_report(final_report)
            
            self.log_info("\n" + "="*80)
            self.log_info("EDA Pipeline Completed Successfully!")
            self.log_info(f"Total execution time: {final_report['metadata']['execution_time_seconds']:.2f}s")
            self.log_info("="*80)
            
            return final_report
            
        except Exception as e:
            self.log_error(f"EDA Pipeline failed: {str(e)}")
            raise
    
    def _execute_context_processing(
        self, 
        data: pd.DataFrame, 
        context: Optional[AnalysisContext]
    ) -> Dict[str, Any]:
        """Execute context agent to process business context"""
        return self.context_agent.execute(data, {"context": context})
    
    def _execute_profiling_summary(
        self,
        data: pd.DataFrame,
        context_result: Dict,
        v01_profile: Optional[Dict],
        v02_quality: Optional[Dict],
        v03_cleaned_meta: Optional[Dict]
    ) -> Dict[str, Any]:
        """Generate comprehensive profiling summary"""
        return self.profiling_agent.execute(
            data, 
            {
                "context_result": context_result,
                "v01_profile": v01_profile,
                "v02_quality": v02_quality,
                "v03_cleaned_meta": v03_cleaned_meta
            }
        )
    
    def _execute_univariate_analysis(
        self, 
        data: pd.DataFrame, 
        context_result: Dict
    ) -> AnalysisResult:
        """Run univariate analysis"""
        if not self.eda_config.enable_univariate:
            self.log_info("Univariate analysis disabled, skipping...")
            return None
        
        return self.univariate_analyzer.execute(data, context_result)
    
    def _execute_bivariate_analysis(
        self, 
        data: pd.DataFrame, 
        context_result: Dict
    ) -> AnalysisResult:
        """Run bivariate analysis"""
        if not self.eda_config.enable_bivariate:
            self.log_info("Bivariate analysis disabled, skipping...")
            return None
        
        return self.bivariate_analyzer.execute(data, context_result)
    
    def _execute_multivariate_analysis(
        self, 
        data: pd.DataFrame, 
        context_result: Dict
    ) -> AnalysisResult:
        """Run multivariate analysis"""
        if not self.eda_config.enable_multivariate:
            self.log_info("Multivariate analysis disabled, skipping...")
            return None
        
        return self.multivariate_analyzer.execute(data, context_result)
    
    def _execute_specialized_analysis(
        self, 
        data: pd.DataFrame, 
        context_result: Dict
    ) -> Dict[str, AnalysisResult]:
        """Run specialized analyzers based on data characteristics"""
        results = {}
        
        # Time series analysis
        if self.eda_config.enable_time_series:
            # Extract context safely - initialize time_col first
            time_col = None
            
            if isinstance(context_result, dict):
                context_dict = context_result.get("context", {})
                # Handle both dict and AnalysisContext object
                if hasattr(context_dict, 'time_column'):
                    time_col = context_dict.time_column
                elif isinstance(context_dict, dict):
                    time_col = context_dict.get("time_column")
            else:
                context_dict = getattr(context_result, "context", {})
                if hasattr(context_dict, 'time_column'):
                    time_col = context_dict.time_column
                elif isinstance(context_dict, dict):
                    time_col = context_dict.get("time_column")
            
            # Run time series analysis only if time column exists and is valid
            if time_col and time_col in data.columns:
                self.log_info(f"  - Time series analysis on '{time_col}'")
                results["time_series"] = self.timeseries_analyzer.execute(
                    data,
                    {
                        "time_column": time_col,
                        **(context_dict if isinstance(context_dict, dict) else {})
                    }
                )
            else:
                if self.eda_config.enable_time_series:
                    self.log_info("  - Time series analysis skipped (no valid time column)")
        
        return results
    
    def _generate_hypotheses(
        self,
        context_result: Dict,
        profile_summary: Dict,
        univariate_results: AnalysisResult,
        bivariate_results: AnalysisResult,
        multivariate_results: AnalysisResult
    ) -> List[str]:
        """Generate hypotheses using LLM"""
        if not self.eda_config.generate_hypotheses:
            return []
        
        hypothesis_input = {
            "context": context_result,
            "profile": profile_summary,
            "univariate": univariate_results,
            "bivariate": bivariate_results,
            "multivariate": multivariate_results
        }
        
        result = self.hypothesis_generator.execute(hypothesis_input)
        return result.results.get("hypotheses", [])
    
    def _generate_insights(
        self,
        context_result: Dict,
        univariate_results: AnalysisResult,
        bivariate_results: AnalysisResult,
        multivariate_results: AnalysisResult,
        specialized_results: Dict
    ) -> List[Dict[str, Any]]:
        """Generate narrative insights using LLM"""
        if not self.eda_config.generate_narratives:
            return []
        
        insights_input = {
            "context": context_result,
            "univariate": univariate_results,
            "bivariate": bivariate_results,
            "multivariate": multivariate_results,
            "specialized": specialized_results
        }
        
        result = self.insight_narrator.execute(insights_input)
        return result.results.get("insights", [])
    
    def _prioritize_insights(
        self, 
        insights: List[Dict], 
        context_result: Dict
    ) -> List[Dict]:
        """Prioritize and rank insights"""
        result = self.insight_prioritizer.execute(
            {"insights": insights, "context": context_result}
        )
        return result.results.get("prioritized_insights", [])
    
    def _run_guardrails(
        self,
        data: pd.DataFrame,
        bivariate_results: AnalysisResult,
        multivariate_results: AnalysisResult
    ) -> List[str]:
        """Run guardrails validation"""
        result = self.guardrails.execute(
            data,
            {
                "bivariate": bivariate_results,
                "multivariate": multivariate_results
            }
        )
        return result.warnings
    
    def _compile_report(self, **kwargs) -> Dict[str, Any]:
        """Compile final EDA report"""
        return {
            "metadata": {
                "version": "0.4",
                "timestamp": datetime.now().isoformat(),
                "execution_time_seconds": kwargs.get("execution_time", 0),
                "config": self.eda_config.__dict__
            },
            "context": kwargs.get("context_result"),
            "profile_summary": kwargs.get("profile_summary"),
            "analyses": {
                "univariate": kwargs.get("univariate_results"),
                "bivariate": kwargs.get("bivariate_results"),
                "multivariate": kwargs.get("multivariate_results"),
                "specialized": kwargs.get("specialized_results")
            },
            "hypotheses": kwargs.get("hypotheses", []),
            "insights": kwargs.get("insights", []),
            "warnings": kwargs.get("warnings", []),
            "execution_log": self.execution_log
        }
    
    def _save_report(self, report: Dict[str, Any]):
        """Save EDA report to disk"""
        output_dir = Path(self.eda_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_dir / f"eda_report_{timestamp}.json"
        
        # Convert non-serializable objects
        serializable_report = self._make_serializable(report)
        
        with open(report_path, 'w') as f:
            json.dump(serializable_report, f, indent=2)
        
        self.log_info(f"Report saved to: {report_path}")
    
    def _make_serializable(self, obj, _seen=None):
        """
        Recursively convert objects to JSON-serializable format.
        
        Handles:
        - pandas DataFrames and Series
        - pandas dtype objects (including as dict keys!)
        - numpy arrays and scalar types
        - datetime objects
        - AnalysisResult objects
        - Nested dicts/lists
        - Objects with __dict__
        """
        import numpy as np
        
        # Circular reference protection
        if _seen is None:
            _seen = set()
        
        obj_id = id(obj)
        if obj_id in _seen:
            return "[Circular Reference]"
        
        # Handle None
        if obj is None:
            return None
        
        # Handle basic JSON-safe types
        if isinstance(obj, (str, int, float, bool)):
            return obj
        
        # Handle numpy scalar types
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        
        # Handle datetime
        if isinstance(obj, datetime):
            return obj.isoformat()
        
        # Handle pandas DataFrame/Series
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        if isinstance(obj, pd.Series):
            return obj.to_dict()
        
        # Handle pandas dtype objects (the root cause of the error!)
        if hasattr(obj, 'name') and 'Dtype' in type(obj).__name__:
            return str(obj)
        
        # Handle AnalysisResult objects
        if isinstance(obj, AnalysisResult):
            _seen.add(obj_id)
            return self._make_serializable(obj.__dict__, _seen)
        
        # Handle dictionaries - CRITICAL: convert keys to strings!
        if isinstance(obj, dict):
            _seen.add(obj_id)
            result = {}
            for k, v in obj.items():
                # Convert any non-string key to string
                if not isinstance(k, (str, int, float, bool, type(None))):
                    k = str(k)
                result[k] = self._make_serializable(v, _seen)
            return result
        
        # Handle lists and tuples
        if isinstance(obj, (list, tuple)):
            _seen.add(obj_id)
            return [self._make_serializable(item, _seen) for item in obj]
        
        # Handle sets
        if isinstance(obj, set):
            return list(obj)
        
        # Handle objects with __dict__
        if hasattr(obj, '__dict__'):
            _seen.add(obj_id)
            return self._make_serializable(obj.__dict__, _seen)
        
        # Fallback: convert to string
        try:
            return str(obj)
        except:
            return f"[Unserializable: {type(obj).__name__}]"

