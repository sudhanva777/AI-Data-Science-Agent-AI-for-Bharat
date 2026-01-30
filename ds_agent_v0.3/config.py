"""
AI Data Science Employee v0.2 - Configuration
All thresholds, weights, and system constants
"""

# ==================== DATA QUALITY THRESHOLDS ====================

THRESHOLDS = {
    # Missing data thresholds
    'missing_critical': 0.50,      # 50%+ missing = critical
    'missing_high': 0.30,           # 30-50% missing = high severity
    'missing_moderate': 0.10,       # 10-30% missing = moderate
    
    # Cardinality checks
    'cardinality_ratio': 0.50,      # Unique/total ratio threshold
    'cardinality_absolute': 50,     # Minimum unique count to flag
    
    # Other quality metrics
    'near_constant_ratio': 0.95,    # Mode frequency for near-constant
    'outlier_pct': 0.05,            # 5% outliers threshold
    'duplicate_threshold': 0.01,    # 1% duplicate rows threshold
    
    # Dataset size considerations
    'min_rows_for_id_check': 1000,  # Avoid false ID detection on small data
    
    # Mixed type detection
    'mixed_type_lower': 0.20,       # Below = text column
    'mixed_type_upper': 0.80,       # Above = numeric column
}

# ==================== SCORING WEIGHTS ====================

SCORE_WEIGHTS = {
    'missing_pct': 0.5,             # -0.5 per 1% missing
    'duplicate_pct': 1.0,           # -1.0 per 1% duplicates
    'constant': 5,                  # -5 per constant column
    'high_cardinality': 3,          # -3 per high-cardinality column
    'mixed_types': 7,               # -7 per mixed-type column
    'likely_identifier': 2,         # -2 per likely ID column
}

# ==================== VERDICT THRESHOLDS ====================

VERDICT_THRESHOLDS = {
    'analysis_ready': 70,           # Score >= 70 with no critical issues
    'not_ready': 50,                # Score < 50 = not analysis-ready
}

# ==================== MEMORY CONFIGURATION ====================

MEMORY_CONFIG = {
    'user_id': 'ds_agent_system',   # System-level memory identifier
    'max_history': 50,              # Maximum datasets to track
    'enable_persistence': True,     # Enable cross-session memory
}

# ==================== LLM CONFIGURATION ====================

LLM_CONFIG = {
    'model': 'llama3',
    'temperature': 0.2,
    'top_p': 0.9,
    'max_tokens': 500,
}

# ==================== COMPARISON THRESHOLDS ====================

COMPARISON_THRESHOLDS = {
    'significant_score_change': 10,  # ±10 points = significant
    'trend_window': 5,               # Look at last 5 datasets for trends
    'degradation_threshold': -15,    # -15 points = degrading trend
    'improvement_threshold': 15,     # +15 points = improving trend
}

# ==================== REPORT FORMATTING ====================

REPORT_CONFIG = {
    'separator_width': 70,
    'enable_color': False,          # Disable for now (cross-platform)
    'export_json': True,            # Enable JSON export
    'export_csv': True,             # Enable CSV export
}

# ==================== ADVANCED CLEANING THRESHOLDS ====================

IQR_MULTIPLIER = 1.5

MIN_VALID_AGE = 0
MAX_VALID_AGE = 120

MIN_VALID_PRICE = 0
