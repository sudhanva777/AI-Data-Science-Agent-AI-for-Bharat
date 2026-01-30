"""
Configuration settings for v0.4 EDA Agent
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class EDAConfig:
    """Main configuration for EDA analysis"""
    
    # Analysis depth levels
    analysis_depth: str = "comprehensive"  # "quick", "standard", "comprehensive"
    
    # Statistical thresholds
    correlation_threshold: float = 0.7
    outlier_std_threshold: float = 3.0
    missing_threshold: float = 0.3
    cardinality_threshold: int = 50  # For categorical variables
    
    # Analysis flags
    enable_univariate: bool = True
    enable_bivariate: bool = True
    enable_multivariate: bool = True
    enable_time_series: bool = True  # Auto-detected
    enable_clustering: bool = True
    enable_pca: bool = True
    
    # LLM settings
    generate_hypotheses: bool = True
    generate_narratives: bool = True
    max_hypotheses: int = 10
    
    # Output settings
    save_plots: bool = True
    plot_format: str = "png"
    output_dir: str = "./eda_outputs"
    
    # Performance
    max_categorical_plots: int = 20
    sample_size_for_plots: int = 10000
    
    # Integration with previous modules
    use_v01_profile: bool = True
    use_v02_quality: bool = True
    use_v03_cleaned: bool = True


@dataclass
class AnalysisContext:
    """Business/domain context for analysis"""
    
    domain: str = "general"  # e.g., "healthcare", "finance", "retail"
    project_goal: str = ""  # e.g., "predict customer churn"
    target_variable: Optional[str] = None
    kpis: List[str] = field(default_factory=list)
    business_rules: Dict[str, Any] = field(default_factory=dict)
    feature_priorities: List[str] = field(default_factory=list)
    time_column: Optional[str] = None
    entity_id_column: Optional[str] = None
    
    # Additional context
    expected_relationships: Dict[str, List[str]] = field(default_factory=dict)
    known_issues: List[str] = field(default_factory=list)
    stakeholder_questions: List[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Standard output format for all analyzers"""
    
    analyzer_name: str
    analysis_type: str
    results: Dict[str, Any]
    insights: List[str]
    visualizations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
