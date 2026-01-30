"""
Guardrails Validator - Sanity checks, bias alerts, suspicious patterns
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from ..core.base_agent import BaseAgent
from ..config.eda_config import AnalysisResult


class GuardrailsValidator(BaseAgent):
    """
    Validates analysis results for:
    - Data leakage
    - Suspicious correlations
    - Bias indicators
    - Statistical anomalies
    """
    
    def __init__(self):
        super().__init__(name="GuardrailsValidator")
    
    def execute(self, data: pd.DataFrame, context: Dict[str, Any]) -> AnalysisResult:
        """
        Run guardrails validation
        
        Args:
            data: Input DataFrame
            context: Dictionary with analysis results
            
        Returns:
            AnalysisResult with warnings and flags
        """
        self.log_info("Running guardrails validation...")
        
        warnings = []
        flags = []
        
        # 1. Check for perfect correlations (data leakage)
        bivariate = context.get("bivariate")
        if bivariate:
            warnings.extend(self._check_perfect_correlations(bivariate))
        
        # 2. Check for suspicious patterns
        warnings.extend(self._check_suspicious_patterns(data))
        
        # 3. Check for potential bias
        warnings.extend(self._check_potential_bias(data))
        
        # 4. Validate statistical assumptions
        warnings.extend(self._validate_statistical_assumptions(context))
        
        self.log_info(f"Generated {len(warnings)} warnings")
        
        return AnalysisResult(
            analyzer_name="GuardrailsValidator",
            analysis_type="validation",
            results={"flags": flags},
            insights=[],
            warnings=warnings,
            metadata={"n_warnings": len(warnings)}
        )
    
    def _check_perfect_correlations(self, bivariate_results: AnalysisResult) -> List[str]:
        """Check for suspiciously perfect correlations"""
        warnings = []
        
        if hasattr(bivariate_results, 'results'):
            pairs = bivariate_results.results.get("correlations", {}).get("pairs", [])
            
            for pair in pairs:
                corr = abs(pair.get("pearson_correlation", 0))
                if corr > 0.99:
                    warnings.append(
                        f"⚠️ POTENTIAL DATA LEAKAGE: Perfect correlation ({corr:.4f}) between "
                        f"{pair['feature1']} and {pair['feature2']}"
                    )
        
        return warnings
    
    def _check_suspicious_patterns(self, data: pd.DataFrame) -> List[str]:
        """Check for suspicious data patterns"""
        warnings = []
        
        # Check for constant columns
        for col in data.columns:
            if data[col].nunique() == 1:
                warnings.append(f"⚠️ Constant column detected: {col} (no variance)")
        
        # Check for duplicate rows
        n_duplicates = data.duplicated().sum()
        if n_duplicates > len(data) * 0.1:
            warnings.append(
                f"⚠️ High duplicate rate: {n_duplicates} duplicates ({n_duplicates/len(data)*100:.1f}%)"
            )
        
        # Check for suspiciously round numbers
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if len(data[col].dropna()) > 0:
                # Check if most values are multiples of 10
                values = data[col].dropna()
                round_values = (values % 10 == 0).sum()
                if round_values > len(values) * 0.9:
                    warnings.append(
                        f"⚠️ Suspiciously round values in {col} ({round_values/len(values)*100:.1f}% multiples of 10)"
                    )
        
        return warnings
    
    def _check_potential_bias(self, data: pd.DataFrame) -> List[str]:
        """Check for potential bias in data"""
        warnings = []
        
        # Check for class imbalance in categorical columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            value_counts = data[col].value_counts(normalize=True)
            if len(value_counts) > 0:
                max_proportion = value_counts.max()
                if max_proportion > 0.95:
                    warnings.append(
                        f"⚠️ Extreme class imbalance in {col}: {value_counts.index[0]} "
                        f"represents {max_proportion*100:.1f}% of data"
                    )
        
        return warnings
    
    def _validate_statistical_assumptions(self, context: Dict) -> List[str]:
        """Validate statistical test assumptions"""
        warnings = []
        
        # Check if correlations were computed on small samples
        # This is a placeholder for more sophisticated checks
        
        return warnings
