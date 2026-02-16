# DS Agent v0.4 — Automated EDA Agent

[![Version](https://img.shields.io/badge/version-0.4-blue.svg)](https://github.com/sudhanva777/AI-Data-Science-Employee)
[![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Module Structure](#module-structure)
- [Configuration](#configuration)
- [Integration](#integration)
- [Examples](#examples)

---

## 🎯 Overview

**DS Agent v0.4** is a production-grade **Automated Exploratory Data Analysis (EDA) Agent** that performs human-like data exploration with LLM-powered intelligence. It automates the complete EDA workflow from data profiling to hypothesis generation, providing insights comparable to an experienced data scientist.

### Purpose

Perform comprehensive, statistically rigorous exploratory data analysis with AI-powered insights generation.

### Key Capabilities

- **Univariate Analysis**: Distributions, outliers, skewness, normality tests
- **Bivariate Analysis**: Correlations, ANOVA, chi-square tests, relationship detection
- **Multivariate Analysis**: PCA (Principal Component Analysis), K-means clustering
- **AI-Powered Intelligence**: LLM-based hypothesis generation and insight narration
- **Business Context Integration**: Domain-aware analysis with goal-oriented prioritization
- **Pipeline Integration**: Seamless integration with v0.1-v0.3 outputs

---

## 🏗️ Architecture

### 11-Step Pipeline

The EDA Agent follows a systematic 11-step execution flow:

```
┌─────────────────────────────────────────────────────────────┐
│                    EDA Controller Agent                      │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 1: Context Processing                                  │
│  • Business goals, feature priorities, domain understanding  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 2: Profiling Summary (v0.1-v0.3 Integration)          │
│  • Dataset summary consolidation from previous stages        │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 3: Univariate Analysis                                 │
│  • Distribution analysis, outliers, normality tests          │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 4: Bivariate Analysis                                  │
│  • Correlations, statistical tests, relationships            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 5: Multivariate Analysis                               │
│  • PCA, clustering, component interpretation                 │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 6: Specialized Analysis                                │
│  • Time series, geographic (when applicable)                 │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 7: Hypothesis Generation (LLM)                         │
│  • AI-powered hypothesis creation via Ollama                 │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 8: Insight Narration (LLM)                             │
│  • Natural language insight generation                       │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 9: Insight Prioritization                              │
│  • Multi-factor scoring and ranking                          │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 10: Guardrails Validation                              │
│  • Data leakage, bias, suspicious pattern detection          │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 11: Report Compilation                                 │
│  • Comprehensive JSON report generation                      │
└─────────────────────────────────────────────────────────────┘
```

### Core Components

#### 1. **Agents Layer** (Intelligence)
- **ContextAgent**: Processes business context, detects data characteristics
- **ProfilingSummaryAgent**: Integrates v0.1-v0.3 outputs
- **HypothesisGeneratorAgent**: LLM-based hypothesis creation
- **InsightNarratorAgent**: Converts statistics to business language
- **InsightPrioritizer**: Ranks insights by business value

#### 2. **Analyzers Layer** (Statistical Analysis)
- **UnivariateAnalyzer**: Single variable analysis
- **BivariateAnalyzer**: Relationship detection
- **MultivariateAnalyzer**: PCA, clustering
- **TimeSeriesAnalyzer**: Temporal analysis (specialized)

#### 3. **Validators Layer** (Quality Gates)
- **GuardrailsValidator**: Detects data leakage, bias, suspicious patterns

#### 4. **Orchestration Layer**
- **EDAControllerAgent**: Main pipeline orchestrator

---

## ✨ Features

### 1. Comprehensive Statistical Analysis

- **Univariate Analysis**:
  - Numeric: mean, median, std, skewness, kurtosis
  - Categorical: mode, entropy, cardinality
  - Outlier detection (IQR and Z-score methods)
  - Normality testing (Shapiro-Wilk)

- **Bivariate Analysis**:
  - Correlation analysis (Pearson, Spearman)
  - Statistical tests (ANOVA, chi-square, t-test)
  - Effect size measures (Cramér's V)
  - Group statistics and comparisons

- **Multivariate Analysis**:
  - Principal Component Analysis (PCA)
  - K-means clustering
  - Component interpretation
  - Cluster quality metrics

### 2. LLM-Powered Intelligence

- **Local LLM Integration** (Ollama/Llama3):
  - Hypothesis generation based on data patterns
  - Natural language insight narration
  - Context-aware business language
  - Fallback mode without LLM

### 3. Business Context Awareness

- Domain-specific analysis
- Goal-oriented prioritization
- KPI-focused insights
- Stakeholder question addressing

### 4. Production-Grade Code Quality

- Clean OOP design with base classes
- Type hints and comprehensive docstrings
- Error handling and logging
- Modular separation of concerns
- Extensible architecture

### 5. Pipeline Integration

- Seamless integration with previous stages (v0.1-v0.3)
- Forward compatibility with feature engineering (v0.5-v0.6)
- Standardized output format

---

## 📦 Installation

### Prerequisites

- Python 3.8+
- Ollama installed and running (for LLM features)

### Install Dependencies

```bash
# From the ds_agent_v0_4 directory
pip install -r requirements.txt
```

### Required Packages

```
pandas>=1.3.0
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=0.24.0
requests>=2.26.0
```

### Ollama Setup (Optional but Recommended)

```bash
# Install Ollama from https://ollama.ai

# Start Ollama server
ollama serve

# Pull required model
ollama pull llama3:8b
```

---

## 🚀 Usage

### Basic Usage

```python
from ds_agent_v0_4.modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext
import pandas as pd

# Load your dataset
df = pd.read_csv('your_dataset.csv')

# Configure analysis context
context = AnalysisContext(
    domain="e-commerce",
    project_goal="predict customer churn",
    target_variable="churned",
    kpis=["churned", "lifetime_value", "engagement_score"]
)

# Configure EDA settings
config = EDAConfig(
    analysis_depth="comprehensive",  # Options: quick, standard, comprehensive
    generate_hypotheses=True,
    generate_narratives=True,
    use_llm=True
)

# Execute EDA pipeline
controller = EDAControllerAgent(config=config)
report = controller.execute(data=df, context=context)

# Access results
print(f"Total insights: {len(report['insights'])}")
print(f"Hypotheses generated: {len(report['hypotheses'])}")
print(f"Warnings: {len(report['guardrails']['warnings'])}")
```

### Quick Analysis Mode

```python
# For rapid exploration
config = EDAConfig(
    analysis_depth="quick",
    generate_hypotheses=False,
    generate_narratives=False
)

controller = EDAControllerAgent(config=config)
report = controller.execute(data=df)
```

### Without LLM (Fallback Mode)

```python
config = EDAConfig(
    analysis_depth="standard",
    use_llm=False  # Uses rule-based insights instead
)

controller = EDAControllerAgent(config=config)
report = controller.execute(data=df)
```

### Running the Example

```bash
# From the project root
cd ds_agent_v0_4
python examples/run_eda_pipeline.py
```

---

## 📁 Module Structure

```
ds_agent_v0_4/
│
├── modules/
│   └── v0_4_eda_agent/
│       │
│       ├── config/                         # Configuration
│       │   ├── eda_config.py              # Main EDA configuration
│       │   └── llm_config.py              # LLM settings & prompts
│       │
│       ├── core/                           # Core orchestration
│       │   ├── base_agent.py              # Abstract base for agents
│       │   └── eda_controller.py          # Main orchestrator ⭐
│       │
│       ├── agents/                         # Intelligence layer
│       │   ├── context_agent.py           # Context processing ⭐
│       │   ├── profiling_summary_agent.py # v0.1-v0.3 integration
│       │   ├── hypothesis_generator_agent.py  # LLM hypotheses
│       │   ├── insight_narrator_agent.py  # LLM narratives ⭐
│       │   └── insight_prioritizer.py     # Insight ranking
│       │
│       ├── analyzers/                      # Statistical analysis
│       │   ├── base_analyzer.py           # Abstract base
│       │   ├── univariate_analyzer.py     # Single variable ⭐
│       │   ├── bivariate_analyzer.py      # Relationships ⭐
│       │   ├── multivariate_analyzer.py   # PCA, clustering
│       │   └── specialized/
│       │       └── time_series_analyzer.py  # Temporal analysis
│       │
│       ├── validators/
│       │   └── guardrails_validator.py    # Sanity checks
│       │
│       └── utils/
│           └── llm_client.py              # Ollama integration ⭐
│
├── examples/
│   └── run_eda_pipeline.py                # Complete demo ⭐
│
├── requirements.txt                        # Dependencies
├── DELIVERY_SUMMARY.md                     # Project summary
└── README.md                               # This file
```

⭐ = Core production modules

---

## ⚙️ Configuration

### EDAConfig Options

```python
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import EDAConfig

config = EDAConfig(
    # Analysis depth
    analysis_depth="comprehensive",  # quick | standard | comprehensive
    
    # LLM settings
    use_llm=True,
    generate_hypotheses=True,
    generate_narratives=True,
    
    # Statistical thresholds
    correlation_threshold=0.5,
    outlier_z_threshold=3.0,
    high_cardinality_threshold=50,
    
    # Enable/disable specific analyses
    enable_univariate=True,
    enable_bivariate=True,
    enable_multivariate=True,
    enable_specialized=True,
    
    # Output configuration
    save_report=True,
    report_format="json",
    verbose=True
)
```

### AnalysisContext Options

```python
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import AnalysisContext

context = AnalysisContext(
    # Business information
    domain="healthcare",
    project_goal="predict patient readmission",
    
    # Target information
    target_variable="readmitted",
    
    # Feature priorities
    kpis=["readmitted", "length_of_stay", "num_medications"],
    high_priority_features=["age", "diagnosis", "num_procedures"],
    
    # Expected relationships
    expected_relationships=[
        ("age", "num_medications", "positive"),
        ("length_of_stay", "num_procedures", "positive")
    ],
    
    # Stakeholder questions
    stakeholder_questions=[
        "What factors most influence readmission?",
        "Are there distinct patient segments?"
    ]
)
```

---

## 🔗 Integration

### Integration with v0.1-v0.3

The EDA Agent automatically integrates outputs from previous pipeline stages:

```python
# The controller automatically uses:
# - v0.1 profiling results
# - v0.2 quality assessment
# - v0.3 cleaned data

# Simply provide the cleaned DataFrame
report = controller.execute(data=cleaned_df, context=context)
```

### Output Format for v0.5-v0.6

```json
{
  "metadata": {
    "pipeline_version": "v0.4",
    "timestamp": "2026-02-08T10:30:00",
    "analysis_depth": "comprehensive"
  },
  "context": {
    "domain": "banking",
    "target_variable": "churned",
    "problem_type": "classification"
  },
  "univariate_analysis": {
    "numeric_features": [...],
    "categorical_features": [...]
  },
  "bivariate_analysis": {
    "correlations": [...],
    "feature_target_relationships": [...]
  },
  "multivariate_analysis": {
    "pca_results": {...},
    "clustering_results": {...}
  },
  "insights": [
    {
      "category": "correlation",
      "text": "Strong positive correlation (0.87) between tenure and loyalty_score",
      "priority": "high",
      "confidence": 0.95
    }
  ],
  "hypotheses": [
    {
      "text": "Customers with longer tenure are less likely to churn",
      "supporting_evidence": [...],
      "confidence": 0.85
    }
  ],
  "guardrails": {
    "warnings": [],
    "data_leakage_detected": false,
    "class_imbalance": false
  }
}
```

---

## 📊 Examples

### Example 1: Customer Churn Analysis

```python
import pandas as pd
from ds_agent_v0_4.modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext

# Load data
df = pd.read_csv('customer_churn.csv')

# Configure
context = AnalysisContext(
    domain="telecommunications",
    project_goal="reduce customer churn rate by 20%",
    target_variable="Churn",
    kpis=["Churn", "MonthlyCharges", "TotalCharges", "tenure"],
    stakeholder_questions=[
        "What features are most predictive of churn?",
        "Are there distinct customer segments?",
        "Does contract type affect churn rate?"
    ]
)

config = EDAConfig(analysis_depth="comprehensive")

# Execute
controller = EDAControllerAgent(config=config)
report = controller.execute(data=df, context=context)

# Display key insights
for insight in report['insights'][:5]:
    print(f"[{insight['priority'].upper()}] {insight['text']}")
```

### Example 2: Sales Forecasting

```python
context = AnalysisContext(
    domain="retail",
    project_goal="forecast monthly sales",
    target_variable="sales_amount",
    kpis=["sales_amount", "units_sold", "customer_count"]
)

config = EDAConfig(
    analysis_depth="standard",
    enable_specialized=True  # Enable time series analysis
)

controller = EDAControllerAgent(config=config)
report = controller.execute(data=sales_df, context=context)
```

### Example 3: Without LLM Dependencies

```python
# For environments without Ollama
config = EDAConfig(
    analysis_depth="comprehensive",
    use_llm=False,  # Disable LLM features
    generate_hypotheses=False,
    generate_narratives=False
)

controller = EDAControllerAgent(config=config)
report = controller.execute(data=df)

# Statistical insights still available
print(f"Correlations found: {len(report['bivariate_analysis']['correlations'])}")
```

---

## 🎓 Design Patterns

The v0.4 EDA Agent implements several design patterns for maintainability:

1. **Strategy Pattern**: Swappable analyzers
2. **Template Method**: BaseAgent/BaseAnalyzer abstract classes
3. **Factory Pattern**: LLM client creation
4. **Observer Pattern**: Logging system
5. **Chain of Responsibility**: Pipeline execution

---

## 🔒 Data Privacy & Security

- **All processing is local**: No data sent to external services
- **LLM via local Ollama**: No cloud dependencies
- **No data exfiltration**: All outputs stored locally
- **Built-in bias detection**: Guardrails validator checks for bias

---

## 📈 Performance

- **Configurable sampling**: Handle large datasets efficiently
- **Lazy evaluation**: Only enabled analyses run
- **Efficient correlation computation**: Optimized for speed
- **Memory-conscious processing**: Suitable for production environments

---

## 🛠 Troubleshooting

### Common Issues

**Issue**: LLM connection errors
```bash
# Solution: Ensure Ollama is running
ollama serve

# Verify model is available
ollama list | grep llama3
```

**Issue**: Memory errors on large datasets
```python
# Solution: Use sampling
config = EDAConfig(
    analysis_depth="quick",
    enable_multivariate=False  # Skip PCA/clustering
)
```

**Issue**: Import errors
```bash
# Solution: Install from project root
cd /path/to/DS_agent
pip install -r ds_agent_v0_4/requirements.txt
```

---

## 📚 Additional Resources

- **[DELIVERY_SUMMARY.md](./DELIVERY_SUMMARY.md)**: Complete technical specification
- **[Main Project README](../README.md)**: Full pipeline documentation
- **[v0.5 Insights Agent](../ds_agent_v0_5/README.md)**: Next stage in pipeline

---

## 🤝 Contributing

This module is part of the larger AI Data Science Employee project. For contribution guidelines, see the main project README.

---

## 📄 License

This project is licensed under the MIT License. See the main project LICENSE file for details.

---

## 📞 Support

For issues or questions:
1. Check the DELIVERY_SUMMARY.md for technical details
2. Review the examples directory for usage patterns
3. Consult the main project documentation

---

**Status**: Production-Ready ✅

The v0.4 EDA Agent is fully functional and integrated into the AI Data Science Employee pipeline.
