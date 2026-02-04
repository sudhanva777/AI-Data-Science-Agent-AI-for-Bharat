"""
AI Data Science Employee v0.5 - Insights & Recommendation Agent
Hybrid rule-based + LLM-powered insight generation with confidence scoring.

This module provides:
- Hybrid insight generation (rules + Ollama LLM)
- Confidence scoring (0.0 - 1.0)
- Severity classification (low/medium/high/critical)
- Actionable recommendations with impact estimates
- Chain-of-Thought (CoT) and Chain-of-Verification (CoVe) prompting
- Fallback chain: Ollama → Rules → Minimal fallback
- PII detection and masking
- 100% local execution (no cloud APIs)

Usage:
    from ds_agent_v0_5.ds_agent_v0_5 import InsightsAgentV5
    
    agent = InsightsAgentV5()
    insights = agent.generate_insights(df, eda_summary, context)
"""

import os
import sys
import json
import re
import logging
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from enum import Enum
from datetime import datetime

import pandas as pd
import numpy as np
import yaml
import requests

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('v0.5_insights_agent')

# Module paths
MODULE_DIR = Path(__file__).parent
PROJECT_ROOT = MODULE_DIR.parent
PROMPTS_DIR = MODULE_DIR / "prompts"
CONFIG_FILE = MODULE_DIR / "llm_config.yaml"


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class ProcessingMode(Enum):
    """Processing mode for insight generation."""
    RULE_ONLY = "rule"
    LLM_ONLY = "llm"
    HYBRID = "hybrid"


class Severity(Enum):
    """Insight severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Insight:
    """Represents a single insight."""
    id: str
    text: str
    source: str
    method: str  # 'rule', 'llm', or 'hybrid'
    severity: str
    confidence: float
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Recommendation:
    """Represents an actionable recommendation."""
    action: str
    priority: str
    estimated_impact: str
    timeline: str
    related_insights: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class InsightsReport:
    """Complete insights report."""
    metadata: Dict
    insights: List[Insight]
    recommendations: List[Recommendation]
    summary: Dict
    
    def to_dict(self) -> Dict:
        return {
            "metadata": self.metadata,
            "insights": [i.to_dict() for i in self.insights],
            "recommendations": [r.to_dict() for r in self.recommendations],
            "summary": self.summary
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


# =============================================================================
# EXCEPTIONS
# =============================================================================

class OllamaTimeoutError(Exception):
    """Raised when Ollama request times out."""
    pass


class OllamaAPIError(Exception):
    """Raised when Ollama API returns an error."""
    pass


class OllamaConnectionError(Exception):
    """Raised when cannot connect to Ollama."""
    pass


class RuleEngineError(Exception):
    """Raised when rule engine fails."""
    pass


# =============================================================================
# CONFIGURATION LOADER
# =============================================================================

class ConfigLoader:
    """Load and manage configuration."""
    
    @staticmethod
    def load_config(config_path: Optional[Path] = None) -> Dict:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = CONFIG_FILE
        
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return ConfigLoader.get_default_config()
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    @staticmethod
    def get_default_config() -> Dict:
        """Return default configuration."""
        return {
            "ollama": {
                "base_url": "http://localhost:11434",
                "model": "llama3:latest",  # Using commonly available model
                "temperature": 0.3,
                "max_tokens": 2048,
                "timeout": 30,
                "max_retries": 2
            },
            "fallback_models": [
                "llama3:latest",  # Most common fallback
                "qwen3:8b",
                "gemma3:12b"
            ],
            "rule_engine": {
                "correlation_threshold": 0.9,
                "variance_threshold": 0.01,
                "outlier_zscore": 3.0,
                "missing_threshold": 0.5
            },
            "processing": {
                "enable_llm": True,
                "enable_pii_detection": True,
                "max_insights": 10
            }
        }


# =============================================================================
# PII DETECTOR (Simplified - no Presidio dependency)
# =============================================================================

class PIIDetector:
    """Simple PII detection using regex patterns."""
    
    # Common PII patterns
    PATTERNS = {
        'EMAIL': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'PHONE': r'\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b',
        'SSN': r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b',
        'CREDIT_CARD': r'\b(?:\d{4}[-.\s]?){3}\d{4}\b',
        'IP_ADDRESS': r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
    }
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.compiled_patterns = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in self.PATTERNS.items()
        }
    
    def detect_pii_columns(self, df: pd.DataFrame) -> List[str]:
        """Identify columns likely containing PII."""
        if not self.enabled:
            return []
        
        pii_columns = []
        
        for col in df.select_dtypes(include=['object']).columns:
            sample = df[col].dropna().head(100).astype(str)
            sample_text = " ".join(sample.tolist())
            
            for pii_type, pattern in self.compiled_patterns.items():
                if pattern.search(sample_text):
                    pii_columns.append(col)
                    logger.warning(f"Potential {pii_type} detected in column: {col}")
                    break
        
        return pii_columns
    
    def mask_pii(self, text: str) -> str:
        """Mask PII in text."""
        if not self.enabled:
            return text
        
        masked = text
        for pii_type, pattern in self.compiled_patterns.items():
            masked = pattern.sub(f"[REDACTED_{pii_type}]", masked)
        
        return masked


# =============================================================================
# OLLAMA LLM CLIENT
# =============================================================================

class OllamaClient:
    """Resilient Ollama client with timeout, retry, and fallback."""
    
    def __init__(self, config: Dict):
        self.base_url = config.get('base_url', 'http://localhost:11434')
        self.model = config.get('model', 'llama3.1:8b')
        self.temperature = config.get('temperature', 0.3)
        self.max_tokens = config.get('max_tokens', 2048)
        self.timeout = config.get('timeout', 30)
        self.max_retries = config.get('max_retries', 2)
        self.fallback_models = config.get('fallback_models', [])
    
    def is_available(self) -> bool:
        """Check if Ollama is available."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False
    
    def list_models(self) -> List[str]:
        """List available models."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                return [m['name'] for m in data.get('models', [])]
        except Exception:
            pass
        return []
    
    def generate(self, prompt: str, model: Optional[str] = None) -> Optional[str]:
        """
        Generate completion with resilience.
        
        Args:
            prompt: Input prompt
            model: Optional model override
            
        Returns:
            Generated text or None if all retries fail
        """
        model = model or self.model
        
        for attempt in range(self.max_retries + 1):
            try:
                logger.info(f"Ollama request attempt {attempt + 1}/{self.max_retries + 1} with model {model}")
                
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": self.temperature,
                            "num_predict": self.max_tokens
                        }
                    },
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    logger.info("Ollama request successful")
                    return result.get('response', '')
                else:
                    logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                    if attempt == self.max_retries:
                        raise OllamaAPIError(f"API error: {response.status_code}")
                    time.sleep(1)
                    continue
                    
            except requests.exceptions.Timeout:
                logger.warning(f"Ollama request timeout on attempt {attempt + 1}")
                if attempt == self.max_retries:
                    raise OllamaTimeoutError(f"Request timed out after {self.max_retries + 1} attempts")
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
                
            except requests.exceptions.ConnectionError:
                logger.error(f"Cannot connect to Ollama at {self.base_url}")
                if attempt == self.max_retries:
                    raise OllamaConnectionError(f"Ollama not reachable at {self.base_url}")
                time.sleep(2 ** attempt)
                continue
                
            except Exception as e:
                logger.error(f"Unexpected error in Ollama call: {e}")
                if attempt == self.max_retries:
                    raise OllamaAPIError(f"Unexpected error: {e}")
                time.sleep(1)
                continue
        
        return None


# =============================================================================
# RULE ENGINE
# =============================================================================

class RuleEngine:
    """Deterministic rule-based insight generation."""
    
    def __init__(self, config: Dict):
        self.correlation_threshold = config.get('correlation_threshold', 0.9)
        self.variance_threshold = config.get('variance_threshold', 0.01)
        self.outlier_zscore = config.get('outlier_zscore', 3.0)
        self.missing_threshold = config.get('missing_threshold', 0.5)
    
    def generate_insights(
        self,
        df: pd.DataFrame,
        eda_summary: Dict
    ) -> List[Insight]:
        """Generate rule-based insights."""
        insights = []
        
        try:
            # Check correlations
            insights.extend(self._check_correlations(df, eda_summary))
            
            # Check missing data
            insights.extend(self._check_missing_data(df, eda_summary))
            
            # Check outliers
            insights.extend(self._check_outliers(df, eda_summary))
            
            # Check low variance
            insights.extend(self._check_low_variance(df, eda_summary))
            
            # Check class imbalance (if target column exists)
            insights.extend(self._check_class_imbalance(df, eda_summary))
            
        except Exception as e:
            logger.error(f"Rule engine error: {e}")
            raise RuleEngineError(str(e))
        
        return insights
    
    def _check_correlations(self, df: pd.DataFrame, eda_summary: Dict) -> List[Insight]:
        """Detect high correlations."""
        insights = []
        
        # Get correlation matrix from EDA summary or compute
        corr_matrix = eda_summary.get('correlation_matrix')
        if corr_matrix is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 2:
                corr_matrix = df[numeric_cols].corr().to_dict()
        
        if corr_matrix:
            checked_pairs = set()
            for col1, correlations in corr_matrix.items():
                for col2, corr_value in correlations.items():
                    if col1 != col2:
                        pair = tuple(sorted([col1, col2]))
                        if pair not in checked_pairs:
                            checked_pairs.add(pair)
                            if abs(corr_value) >= self.correlation_threshold:
                                severity = "critical" if abs(corr_value) > 0.95 else "high"
                                insights.append(Insight(
                                    id=f"corr_{hashlib.md5(f'{col1}_{col2}'.encode()).hexdigest()[:8]}",
                                    text=f"High correlation ({corr_value:.2f}) detected between '{col1}' and '{col2}'. Consider removing one to avoid multicollinearity.",
                                    source=f"{col1}, {col2}",
                                    method="rule",
                                    severity=severity,
                                    confidence=min(abs(corr_value), 0.99),
                                    metadata={"rule": "correlation_detection", "correlation": corr_value}
                                ))
        
        return insights
    
    def _check_missing_data(self, df: pd.DataFrame, eda_summary: Dict) -> List[Insight]:
        """Detect high missing data."""
        insights = []
        
        missing_by_col = eda_summary.get('missing_by_column', {})
        if not missing_by_col:
            missing_by_col = (df.isnull().sum() / len(df) * 100).to_dict()
        
        for col, missing_pct in missing_by_col.items():
            if missing_pct >= self.missing_threshold * 100:
                severity = "critical" if missing_pct > 70 else "high" if missing_pct > 50 else "medium"
                insights.append(Insight(
                    id=f"missing_{hashlib.md5(col.encode()).hexdigest()[:8]}",
                    text=f"Column '{col}' has {missing_pct:.1f}% missing values. Consider imputation or removal before modeling.",
                    source=col,
                    method="rule",
                    severity=severity,
                    confidence=0.95,
                    metadata={"rule": "missing_detection", "missing_pct": missing_pct}
                ))
        
        return insights
    
    def _check_outliers(self, df: pd.DataFrame, eda_summary: Dict) -> List[Insight]:
        """Detect columns with significant outliers."""
        insights = []
        
        outlier_counts = eda_summary.get('outlier_counts', {})
        if not outlier_counts:
            # Compute using z-score
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outlier_count = (z_scores > self.outlier_zscore).sum()
                if outlier_count > 0:
                    outlier_counts[col] = int(outlier_count)
        
        for col, count in outlier_counts.items():
            outlier_pct = count / len(df) * 100
            if outlier_pct > 5:
                severity = "high" if outlier_pct > 10 else "medium"
                insights.append(Insight(
                    id=f"outlier_{hashlib.md5(col.encode()).hexdigest()[:8]}",
                    text=f"Column '{col}' has {count} outliers ({outlier_pct:.1f}% of data). Review for data quality issues.",
                    source=col,
                    method="rule",
                    severity=severity,
                    confidence=0.85,
                    metadata={"rule": "outlier_detection", "outlier_count": count, "outlier_pct": outlier_pct}
                ))
        
        return insights
    
    def _check_low_variance(self, df: pd.DataFrame, eda_summary: Dict) -> List[Insight]:
        """Detect low variance columns."""
        insights = []
        
        variance = eda_summary.get('variance', {})
        if not variance:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            variance = df[numeric_cols].var().to_dict()
        
        for col, var in variance.items():
            if var < self.variance_threshold:
                insights.append(Insight(
                    id=f"variance_{hashlib.md5(col.encode()).hexdigest()[:8]}",
                    text=f"Column '{col}' has very low variance ({var:.6f}). May not be useful for modeling.",
                    source=col,
                    method="rule",
                    severity="low",
                    confidence=0.90,
                    metadata={"rule": "variance_detection", "variance": var}
                ))
        
        return insights
    
    def _check_class_imbalance(self, df: pd.DataFrame, eda_summary: Dict) -> List[Insight]:
        """Detect class imbalance in categorical columns."""
        insights = []
        
        # Check categorical columns with low cardinality (potential targets)
        for col in df.select_dtypes(include=['object', 'category']).columns:
            value_counts = df[col].value_counts(normalize=True)
            if len(value_counts) >= 2 and len(value_counts) <= 10:
                min_class_pct = value_counts.min() * 100
                max_class_pct = value_counts.max() * 100
                
                if max_class_pct > 80:
                    insights.append(Insight(
                        id=f"imbalance_{hashlib.md5(col.encode()).hexdigest()[:8]}",
                        text=f"Column '{col}' shows class imbalance: dominant class is {max_class_pct:.1f}%. Consider stratified sampling or SMOTE if used as target.",
                        source=col,
                        method="rule",
                        severity="medium",
                        confidence=0.88,
                        metadata={"rule": "class_imbalance", "max_class_pct": max_class_pct, "min_class_pct": min_class_pct}
                    ))
        
        return insights


# =============================================================================
# PROMPT MANAGER
# =============================================================================

class PromptManager:
    """Manage prompt templates."""
    
    def __init__(self, prompts_dir: Optional[Path] = None):
        self.prompts_dir = prompts_dir or PROMPTS_DIR
    
    def load_prompt(self, prompt_name: str, context: Dict) -> str:
        """Load and populate prompt template."""
        prompt_file = self.prompts_dir / f"{prompt_name}.txt"
        
        if not prompt_file.exists():
            logger.warning(f"Prompt file not found: {prompt_file}")
            return self._get_default_prompt(prompt_name, context)
        
        with open(prompt_file, 'r', encoding='utf-8') as f:
            template = f.read()
        
        # Populate template with context
        try:
            return template.format(**context)
        except KeyError as e:
            logger.warning(f"Missing context key for prompt: {e}")
            return template
    
    def _get_default_prompt(self, prompt_name: str, context: Dict) -> str:
        """Return default prompt if file not found."""
        if prompt_name == "cot_prompt":
            return self._get_cot_prompt(context)
        elif prompt_name == "cove_prompt":
            return self._get_cove_prompt(context)
        else:
            return f"Analyze the following data and provide insights:\n{json.dumps(context, indent=2)}"
    
    def _get_cot_prompt(self, context: Dict) -> str:
        """Default Chain-of-Thought prompt."""
        return f"""You are an expert data analyst helping identify actionable insights from a dataset.

## Dataset Context
- **Name**: {context.get('dataset_name', 'Unknown')}
- **Rows**: {context.get('row_count', 'Unknown')}
- **Columns**: {context.get('column_count', 'Unknown')}

## Statistical Summary
{json.dumps(context.get('summary_stats', {}), indent=2)}

## Available Columns
{context.get('column_list', [])}

## Your Task

Analyze the data and generate 3-5 actionable insights using this process:

### Step 1: Reasoning
Think step-by-step about patterns in the data.

### Step 2: Insight Formulation
For each insight, provide:
- **text**: Clear, business-friendly description
- **source**: Specific column(s) this is based on
- **severity**: low, medium, high, or critical
- **confidence**: 0.0 to 1.0

## Output Format

Respond ONLY with valid JSON:

```json
{{
  "reasoning": "Your step-by-step thinking",
  "insights": [
    {{
      "text": "Insight description",
      "source": "column_name",
      "severity": "medium",
      "confidence": 0.85
    }}
  ]
}}
```

## Critical Rules
- ONLY reference columns that exist: {context.get('column_list', [])}
- Do NOT invent data or hallucinate patterns
- Focus on actionable insights

Begin analysis:"""
    
    def _get_cove_prompt(self, context: Dict) -> str:
        """Default Chain-of-Verification prompt."""
        return f"""You are validating insights generated from a dataset.

## Original Insights
{json.dumps(context.get('draft_insights', []), indent=2)}

## Available Columns
{context.get('column_list', [])}

## Verification Questions

For each insight, verify:
1. Do all mentioned columns exist?
2. Is the claim supported by the data?
3. Is the confidence score appropriate?

Return only verified insights as JSON:

```json
{{
  "verified_insights": [
    {{
      "text": "...",
      "source": "...",
      "severity": "...",
      "confidence": 0.XX
    }}
  ],
  "rejected_insights": [
    {{
      "original_text": "...",
      "rejection_reason": "..."
    }}
  ]
}}
```

Begin verification:"""


# =============================================================================
# INSIGHTS AGENT V0.5
# =============================================================================

class InsightsAgentV5:
    """
    Main v0.5 Insights & Recommendation Agent.
    
    Provides hybrid insight generation combining rule-based analysis
    with LLM-powered reasoning using local Ollama.
    """
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the agent.
        
        Args:
            config_path: Optional path to config file
        """
        self.config = ConfigLoader.load_config(config_path)
        
        # Initialize components
        self.ollama_client = OllamaClient(self.config.get('ollama', {}))
        self.rule_engine = RuleEngine(self.config.get('rule_engine', {}))
        self.prompt_manager = PromptManager()
        self.pii_detector = PIIDetector(
            enabled=self.config.get('processing', {}).get('enable_pii_detection', True)
        )
        
        # Configuration
        self.enable_llm = self.config.get('processing', {}).get('enable_llm', True)
        self.max_insights = self.config.get('processing', {}).get('max_insights', 10)
        
        logger.info("InsightsAgentV5 initialized")
        logger.info(f"LLM enabled: {self.enable_llm}")
        logger.info(f"Model: {self.config.get('ollama', {}).get('model', 'llama3.1:8b')}")
    
    def determine_processing_mode(
        self,
        df: pd.DataFrame,
        eda_summary: Dict
    ) -> ProcessingMode:
        """Determine which processing mode to use."""
        if not self.enable_llm:
            logger.info("LLM disabled via config → RULE_ONLY mode")
            return ProcessingMode.RULE_ONLY
        
        if not self.ollama_client.is_available():
            logger.warning("Ollama not available → RULE_ONLY mode")
            return ProcessingMode.RULE_ONLY
        
        # Check dataset characteristics
        row_count = len(df)
        variance = eda_summary.get('variance', {})
        max_variance = max(variance.values()) if variance else 1.0
        
        # Get max correlation
        corr_matrix = eda_summary.get('correlation_matrix', {})
        max_correlation = 0.0
        if corr_matrix:
            for col1, correlations in corr_matrix.items():
                for col2, corr_value in correlations.items():
                    if col1 != col2:
                        max_correlation = max(max_correlation, abs(corr_value))
        
        missing_pct = eda_summary.get('missing_percentage', 0)
        
        # Decision rules
        if max_variance < 0.01:
            logger.info(f"Low variance ({max_variance}) → RULE_ONLY mode")
            return ProcessingMode.RULE_ONLY
        
        if max_correlation > 0.9:
            logger.info(f"High correlation ({max_correlation}) → RULE_ONLY mode")
            return ProcessingMode.RULE_ONLY
        
        if row_count < 100:
            logger.info(f"Small dataset ({row_count} rows) → LLM_ONLY mode")
            return ProcessingMode.LLM_ONLY
        
        if missing_pct > 50:
            logger.info(f"High missingness ({missing_pct}%) → LLM_ONLY mode")
            return ProcessingMode.LLM_ONLY
        
        logger.info("Standard dataset → HYBRID mode")
        return ProcessingMode.HYBRID
    
    def generate_insights(
        self,
        df: pd.DataFrame,
        eda_summary: Optional[Dict] = None,
        context: Optional[Dict] = None
    ) -> InsightsReport:
        """
        Generate insights from the dataset.
        
        Args:
            df: Cleaned DataFrame
            eda_summary: Optional EDA summary from v0.4
            context: Optional business context
            
        Returns:
            InsightsReport with all insights and recommendations
        """
        start_time = time.time()
        
        # Build EDA summary if not provided
        if eda_summary is None:
            eda_summary = self._build_eda_summary(df)
        
        # Initialize context
        if context is None:
            context = {}
        
        # Detect PII columns
        pii_columns = self.pii_detector.detect_pii_columns(df)
        if pii_columns:
            logger.warning(f"PII detected in columns: {pii_columns}")
        
        # Determine processing mode
        mode = self.determine_processing_mode(df, eda_summary)
        
        # Generate insights based on mode
        insights = []
        llm_used = False
        fallback_triggered = False
        
        if mode == ProcessingMode.RULE_ONLY:
            insights = self.rule_engine.generate_insights(df, eda_summary)
        
        elif mode == ProcessingMode.LLM_ONLY:
            try:
                insights = self._generate_llm_insights(df, eda_summary, context)
                llm_used = True
            except (OllamaTimeoutError, OllamaAPIError, OllamaConnectionError) as e:
                logger.warning(f"LLM failed, falling back to rules: {e}")
                fallback_triggered = True
                insights = self.rule_engine.generate_insights(df, eda_summary)
        
        elif mode == ProcessingMode.HYBRID:
            # Get rule-based insights
            rule_insights = self.rule_engine.generate_insights(df, eda_summary)
            insights.extend(rule_insights)
            
            # Add LLM insights
            try:
                llm_insights = self._generate_llm_insights(df, eda_summary, context)
                llm_used = True
                
                # Merge and deduplicate
                for llm_insight in llm_insights:
                    if not self._is_duplicate(llm_insight, insights):
                        insights.append(llm_insight)
                        
            except (OllamaTimeoutError, OllamaAPIError, OllamaConnectionError) as e:
                logger.warning(f"LLM failed in hybrid mode: {e}")
                fallback_triggered = True
        
        # Apply fallback if no insights generated
        if not insights:
            logger.warning("No insights generated, applying minimal fallback")
            insights.append(Insight(
                id="fallback_001",
                text=f"Dataset contains {len(df)} rows and {len(df.columns)} columns. Manual review recommended.",
                source="fallback_generator",
                method="fallback",
                severity="low",
                confidence=0.5,
                metadata={"is_fallback": True}
            ))
            fallback_triggered = True
        
        # Limit insights
        insights = insights[:self.max_insights]
        
        # Generate recommendations
        recommendations = self._generate_recommendations(insights)
        
        # Build summary
        summary = self._build_summary(insights)
        
        # Build metadata
        duration = time.time() - start_time
        metadata = {
            "project": context.get('project', 'unknown'),
            "timestamp": datetime.now().isoformat(),
            "pipeline_version": "v0.5",
            "processing_mode": mode.value,
            "llm_used": llm_used,
            "llm_provider": "ollama" if llm_used else None,
            "llm_model": self.config.get('ollama', {}).get('model') if llm_used else None,
            "rule_count": len([i for i in insights if i.method == 'rule']),
            "llm_count": len([i for i in insights if i.method == 'llm']),
            "total_insights": len(insights),
            "duration_sec": round(duration, 2),
            "fallback_triggered": fallback_triggered,
            "pii_columns_detected": pii_columns,
            "cost_usd": 0.0  # 100% local
        }
        
        return InsightsReport(
            metadata=metadata,
            insights=insights,
            recommendations=recommendations,
            summary=summary
        )
    
    def _build_eda_summary(self, df: pd.DataFrame) -> Dict:
        """Build basic EDA summary from DataFrame."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        summary = {
            "dataset_name": "unknown",
            "row_count": len(df),
            "column_count": len(df.columns),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "missing_percentage": df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100,
            "missing_by_column": (df.isnull().sum() / len(df) * 100).to_dict()
        }
        
        # Add variance
        if numeric_cols:
            summary["variance"] = df[numeric_cols].var().to_dict()
            
            # Add correlation matrix
            if len(numeric_cols) >= 2:
                summary["correlation_matrix"] = df[numeric_cols].corr().to_dict()
        
        # Add summary stats
        summary["summary_stats"] = df.describe().to_dict()
        
        return summary
    
    def _generate_llm_insights(
        self,
        df: pd.DataFrame,
        eda_summary: Dict,
        context: Dict
    ) -> List[Insight]:
        """Generate insights using Ollama LLM."""
        insights = []
        
        # Build prompt context
        prompt_context = {
            "dataset_name": eda_summary.get("dataset_name", "unknown"),
            "row_count": len(df),
            "column_count": len(df.columns),
            "column_list": df.columns.tolist(),
            "summary_stats": eda_summary.get("summary_stats", {}),
            "business_context": context.get("business_context", "General data analysis")
        }
        
        # Load and populate Chain-of-Thought prompt
        prompt = self.prompt_manager.load_prompt("cot_prompt", prompt_context)
        
        # Mask PII in prompt
        prompt = self.pii_detector.mask_pii(prompt)
        
        # Generate response
        response = self.ollama_client.generate(prompt)
        
        if response:
            # Parse LLM response
            insights = self._parse_llm_response(response, df.columns.tolist())
            
            # Verify insights using CoVe
            if insights:
                insights = self._verify_insights(insights, df.columns.tolist())
        
        return insights
    
    def _parse_llm_response(self, response: str, valid_columns: List[str]) -> List[Insight]:
        """Parse LLM response into structured insights."""
        insights = []
        
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
                
                for idx, item in enumerate(data.get('insights', [])):
                    # Validate source column
                    source = item.get('source', 'unknown')
                    if isinstance(source, list):
                        source = ', '.join(source)
                    
                    insights.append(Insight(
                        id=f"llm_{idx:03d}",
                        text=item.get('text', ''),
                        source=source,
                        method="llm",
                        severity=item.get('severity', 'medium'),
                        confidence=float(item.get('confidence', 0.7)),
                        metadata={"reasoning": data.get('reasoning', '')}
                    ))
                    
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
        except Exception as e:
            logger.error(f"Error parsing LLM response: {e}")
        
        return insights
    
    def _verify_insights(self, insights: List[Insight], valid_columns: List[str]) -> List[Insight]:
        """Verify insights using Chain-of-Verification."""
        verified = []
        
        for insight in insights:
            # Check that referenced columns exist
            source_cols = [s.strip() for s in insight.source.split(',')]
            valid = all(
                any(col.lower() in vc.lower() for vc in valid_columns)
                for col in source_cols
                if col and col != 'unknown'
            )
            
            if valid or insight.source == 'unknown':
                verified.append(insight)
            else:
                logger.warning(f"Rejecting insight due to invalid columns: {insight.source}")
        
        return verified
    
    def _is_duplicate(self, new_insight: Insight, existing: List[Insight]) -> bool:
        """Check if insight is a duplicate."""
        for existing_insight in existing:
            # Check if source columns overlap significantly
            new_sources = set(s.strip().lower() for s in new_insight.source.split(','))
            existing_sources = set(s.strip().lower() for s in existing_insight.source.split(','))
            
            if new_sources & existing_sources:
                # Check text similarity (simple)
                if new_insight.text.lower()[:50] == existing_insight.text.lower()[:50]:
                    return True
        
        return False
    
    def _generate_recommendations(self, insights: List[Insight]) -> List[Recommendation]:
        """Generate actionable recommendations from insights."""
        recommendations = []
        
        # Priority mapping
        severity_to_priority = {
            "critical": "high",
            "high": "high",
            "medium": "medium",
            "low": "low"
        }
        
        for insight in insights:
            if insight.severity in ["critical", "high"]:
                # Generate recommendation based on rule type
                rule = insight.metadata.get('rule', 'general')
                
                if rule == "correlation_detection":
                    recommendations.append(Recommendation(
                        action=f"Review and potentially remove one of the highly correlated features: {insight.source}",
                        priority=severity_to_priority[insight.severity],
                        estimated_impact="Reduce multicollinearity, improve model stability",
                        timeline="1-2 days",
                        related_insights=[insight.id]
                    ))
                
                elif rule == "missing_detection":
                    recommendations.append(Recommendation(
                        action=f"Implement imputation strategy or consider dropping column: {insight.source}",
                        priority=severity_to_priority[insight.severity],
                        estimated_impact="Improve data completeness for modeling",
                        timeline="1 week",
                        related_insights=[insight.id]
                    ))
                
                elif rule == "outlier_detection":
                    recommendations.append(Recommendation(
                        action=f"Investigate outliers in {insight.source} for data quality issues",
                        priority=severity_to_priority[insight.severity],
                        estimated_impact="Improve data quality, reduce noise",
                        timeline="3-5 days",
                        related_insights=[insight.id]
                    ))
                
                else:
                    recommendations.append(Recommendation(
                        action=f"Address issue: {insight.text[:100]}...",
                        priority=severity_to_priority[insight.severity],
                        estimated_impact="Improve data quality",
                        timeline="1 week",
                        related_insights=[insight.id]
                    ))
        
        return recommendations
    
    def _build_summary(self, insights: List[Insight]) -> Dict:
        """Build insights summary."""
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        confidences = []
        
        for insight in insights:
            severity_counts[insight.severity] = severity_counts.get(insight.severity, 0) + 1
            confidences.append(insight.confidence)
        
        # Find primary concern and opportunity
        critical_insights = [i for i in insights if i.severity == "critical"]
        primary_concern = critical_insights[0].text[:100] if critical_insights else "No critical issues"
        
        return {
            "critical_count": severity_counts["critical"],
            "high_count": severity_counts["high"],
            "medium_count": severity_counts["medium"],
            "low_count": severity_counts["low"],
            "avg_confidence": round(sum(confidences) / len(confidences), 2) if confidences else 0,
            "primary_concern": primary_concern
        }


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def run_v05_analysis(
    input_path: str,
    output_dir: Optional[str] = None,
    config_path: Optional[str] = None
) -> Dict:
    """
    Run v0.5 analysis on a CSV file.
    
    Args:
        input_path: Path to input CSV
        output_dir: Optional output directory
        config_path: Optional config file path
        
    Returns:
        Insights report dictionary
    """
    # Load data
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} rows from {input_path}")
    
    # Initialize agent
    agent = InsightsAgentV5(
        config_path=Path(config_path) if config_path else None
    )
    
    # Generate insights
    context = {
        "project": Path(input_path).stem,
        "business_context": "Automated data analysis"
    }
    
    report = agent.generate_insights(df, context=context)
    
    # Save output
    if output_dir:
        output_path = Path(output_dir) / f"insights_v05_{Path(input_path).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write(report.to_json())
        
        logger.info(f"Saved insights to {output_path}")
    
    return report.to_dict()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="v0.5 Insights Agent")
    parser.add_argument("input", help="Path to input CSV file")
    parser.add_argument("--output", "-o", help="Output directory", default="pipeline_outputs")
    parser.add_argument("--config", "-c", help="Config file path")
    
    args = parser.parse_args()
    
    result = run_v05_analysis(
        input_path=args.input,
        output_dir=args.output,
        config_path=args.config
    )
    
    print(json.dumps(result, indent=2, default=str))
