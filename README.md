# AI Data Science Employee (AI DS Agent)

**Production-Grade Data Quality, Cleaning & Automated EDA System**

[![Version](https://img.shields.io/badge/version-0.8-blue.svg)](https://github.com/sudhanva777/AI-Data-Science-Employee)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)]()
[![Pipeline](https://img.shields.io/badge/pipeline-v0.1→v0.8-purple.svg)]()
[![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Llama3-red.svg)](https://ollama.ai)
[![AutoML](https://img.shields.io/badge/AutoML-Optuna%20%7C%20XGBoost%20%7C%20LightGBM-yellow.svg)]()
[![RL](https://img.shields.io/badge/RL-Q--Learning%20%7C%20Bandits-cyan.svg)]()


---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Architecture Evolution](#architecture-evolution)
- [Key Features](#key-features)
- [Design Principles](#design-principles)
- [Folder Structure](#folder-structure)
- [Quick Start](#quick-start)
- [Example Results](#example-results)
- [Future Roadmap](#future-roadmap)
- [Technical Stack](#technical-stack)
- [Contributing](#contributing)

---

## 🎯 Project Overview

**AI Data Science Employee** is a production-style, modular AI system that automates the complete data science workflow from quality validation to exploratory data analysis. The system simulates a real-world data science team by:

- **Profiling** datasets with professional analysis reports (v0.1)
- **Detecting** data quality issues deterministically (v0.2)
- **Scoring** dataset readiness with mathematical precision (v0.2)
- **Automatically remediating** safe issues with full audit trails (v0.3)
- **Analyzing** data comprehensively with statistical rigor (v0.4)
- **Generating** LLM-powered insights and hypotheses (v0.4)
- **Producing** comprehensive reports with before/after comparisons

The system follows enterprise-grade design principles: deterministic logic, modular architecture, conservative cleaning strategies, and complete traceability. LLMs are used for explanation generation and insight narration—never for decision-making.

---

## 🏗️ Architecture Evolution

The project has evolved through **eight major versions**, each building upon the previous:

### [v0.1 — Data Profiler](./ds_agent_v0_1/README.md)

**Purpose**: Professional dataset understanding and description

**Capabilities**:
- Dataset shape and schema analysis
- Summary statistics generation
- Structural understanding (data types, missing values, distributions)
- Professional analysis reports using local LLM (Ollama/Llama3)

**Key Features**:
- Grounded analysis (no hallucinations)
- Real data inspection using pandas profiling
- Human-quality analysis reports
- Non-technical client-friendly output

**Technology**:
- Pandas for data inspection
- Ollama (local LLaMA) for report generation
- JSON-structured responses

---

### [v0.2 — Quality Gatekeeper](./ds_agent_v0_2/README.md)

**Purpose**: Deterministic data quality detection and scoring

**Capabilities**:
- **Missing Value Detection**: Flags columns with 50%+, 30-50%, or 10-30% missing data
- **Duplicate Detection**: Identifies duplicate rows (threshold: 1% of dataset)
- **Constant Column Detection**: Finds zero-variance columns
- **Mixed-Type Detection**: Identifies columns with ambiguous numeric/text patterns
- **Cardinality Analysis**: Flags high-cardinality categorical columns
- **Likely Identifier Detection**: Identifies numeric columns likely to be IDs (uniqueness >90%)
- **Deterministic Quality Scoring**: Mathematical score (0-100) based on weighted penalties
- **Verdict Engine**: Classifies datasets as "Analysis-Ready", "Usable But Clean First", or "Not Analysis-Ready"
- **Historical Comparison**: Compares current dataset to past analyses
- **Trend Detection**: Identifies quality trends across multiple datasets
- **Persistent Memory**: Stores analysis history using Mem0 + Qdrant

**Key Features**:
- **100% Deterministic**: Same input always produces same output
- **LLM Only for Explanation**: Language models generate human-readable explanations, never make decisions
- **Memory Observes, Never Controls**: Historical data informs but doesn't override current analysis
- **Configurable Thresholds**: All detection thresholds centralized in `config.py`
- **Comprehensive Reporting**: Structured reports with severity-based issue grouping

**Technology**:
- Pandas for data analysis
- Mem0 for memory management
- Qdrant (local file-based) for vector storage
- Ollama (nomic-embed-text) for embeddings
- Ollama (llama3) for explanations

**Quality Score Formula**:
```
Base Score: 100.0
- Missing Data Penalty: -0.5 per 1% missing
- Duplicate Penalty: -1.0 per 1% duplicates
- Constant Column Penalty: -5 per column
- High Cardinality Penalty: -3 per column
- Mixed Type Penalty: -7 per column
- Identifier Penalty: -2 per column
Final Score: max(0.0, rounded_score)
```

---

### [v0.3 — Auto Remediation Engine](./ds_agent_v0.3/README_v03.md)

**Purpose**: Safe, automated data cleaning with advanced rules

**Capabilities**:

#### Core Cleaning Operations

| Issue Type | Trigger | Action | Safety |
|------------|---------|--------|--------|
| **Duplicate Rows** | `DUPLICATE_ROWS` | `df.drop_duplicates()` | ✅ Safe |
| **Constant Columns** | `CONSTANT` | Drop column | ✅ Safe |
| **High Missing (>30%)** | `MISSING_HIGH` + severity HIGH/CRITICAL | Drop column | ✅ Safe |
| **Moderate Missing (10-30%)** | `MISSING_MODERATE` | Impute (median/mode) | ✅ Safe |
| **Mixed Types** | `MIXED_TYPES` | Coerce to numeric if >80% numeric | ⚠️ Creates NaN |
| **Identifiers** | `LIKELY_IDENTIFIER` | Exclude from analysis (keep in df) | ✅ Safe |
| **High Cardinality** | `HIGH_CARDINALITY` | Flag only (no auto-drop) | ✅ Safe |

#### Advanced Cleaning Rules

1. **IQR Outlier Handling**
   - Removes outliers using Interquartile Range (IQR) method
   - Configurable multiplier (default: 1.5, standard statistical threshold)
   - Only applies to numeric columns
   - Only removes outliers if severity is HIGH or CRITICAL
   - Formula: `Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`

2. **Text Normalization**
   - Strips leading/trailing whitespace
   - Converts to lowercase
   - Applies to object/string columns only
   - Tracks number of values normalized

3. **Invalid Numeric Range Fixes**
   - Sets out-of-range values to NaN (doesn't delete rows)
   - Configurable min/max bounds per column
   - Smart defaults for common columns (e.g., age: 0-120, price: >=0)
   - Preserves data structure while marking invalid values

**Cleaning Modes**:

- **Standard Mode** (default): Applies all safe cleaning operations
- **Conservative Mode**: Only removes duplicates and constant columns
- **Aggressive Mode**: Standard + drops high-cardinality columns

**Integration Flow**:
```
v0.2 (Quality Gatekeeper)
    ↓ Detects Issues
    ↓ Computes Score
v0.3 (Auto Cleaner)
    ↓ Executes Safe Cleaning
    ↓ Re-runs v0.2 Analysis
    ↓ Computes New Score
    ↓ Reports Improvement
```

**Technology**:
- Inherits all v0.2 capabilities
- Modular cleaning rules architecture
- Deterministic cleaning operations
- Full audit trail for all actions

---

### [v0.4 — Automated EDA Agent ⭐ NEW](./ds_agent_v0_4/modules/v0_4_eda_agent/README.md)

**Purpose**: Human-like exploratory data analysis with LLM-powered insights

**Capabilities**:

#### Comprehensive Statistical Analysis
- **Univariate Analysis**: Distributions, outliers, skewness, kurtosis, normality tests
- **Bivariate Analysis**: Correlations (Pearson, Spearman), ANOVA, chi-square tests, effect sizes
- **Multivariate Analysis**: PCA, K-means clustering, component interpretation
- **Specialized Analysis**: Time series patterns, geographic analysis (extensible)

#### AI-Powered Intelligence
- **Hypothesis Generation**: LLM generates testable hypotheses based on findings
- **Insight Narration**: Converts statistical results to business language
- **Context-Aware Prioritization**: Ranks insights by business value
- **Anomaly Explanation**: Suggests reasons for detected patterns

#### Data Quality Guardrails
- **Data Leakage Detection**: Identifies perfect correlations
- **Class Imbalance Warnings**: Flags skewed target distributions
- **Bias Detection**: Alerts on suspicious patterns
- **Sanity Checks**: Validates analysis integrity

**Architecture**:
```
EDAControllerAgent (Orchestrator)
├── ContextAgent          - Business context processing
├── ProfilingSummaryAgent - v0.1-v0.3 integration
├── UnivariateAnalyzer    - Single variable analysis
├── BivariateAnalyzer     - Pairwise relationships
├── MultivariateAnalyzer  - PCA, clustering
├── TimeSeriesAnalyzer    - Temporal patterns
├── HypothesisGenerator   - LLM-powered hypotheses
├── InsightNarrator       - Statistical → Natural language
├── InsightPrioritizer    - Importance ranking
└── GuardrailsValidator   - Sanity checks, bias detection
```

**11-Step Pipeline**:
1. Context processing (business goals, feature priorities)
2. Profiling summary (v0.1-v0.3 integration)
3. Univariate analysis (distributions, outliers)
4. Bivariate analysis (correlations, relationships)
5. Multivariate analysis (PCA, clustering)
6. Specialized analysis (time series, etc.)
7. Hypothesis generation (LLM)
8. Insight narration (LLM)
9. Insight prioritization
10. Guardrails validation
11. Report compilation

**Key Features**:
- **Context-Aware**: Prioritizes features based on business goals
- **LLM Integration**: Uses Ollama (llama3:8b) for natural language generation
- **Fallback Mode**: Works without LLM using rule-based alternatives
- **Modular Design**: Easy to extend with new analyzers
- **Production-Ready**: Comprehensive error handling and logging

**Technology**:
- Pandas, NumPy for data manipulation
- SciPy, scikit-learn for statistical analysis
- Ollama (llama3:8b) for LLM features
- JSON-structured comprehensive reports

**Output Format**:
```json
{
  "metadata": { "version": "0.4", "execution_time": 47.15 },
  "context": { "business_goals", "feature_priorities" },
  "profile_summary": { "dataset_overview", "v0.1-v0.3_integration" },
  "analyses": {
    "univariate": { "distributions", "outliers" },
    "bivariate": { "correlations", "relationships" },
    "multivariate": { "pca", "clustering" },
    "specialized": { "time_series", "geographic" }
  },
  "hypotheses": [ "LLM-generated testable hypotheses" ],
  "insights": [ "Prioritized narrative insights" ],
  "warnings": [ "Data quality and bias alerts" ]
}
```

---

### [v0.5 — Insights & Recommendation Agent](./ds_agent_v0_5/README.md)

**Purpose**: Hybrid rule-based + LLM-powered insight generation with confidence scoring

**Capabilities**:

#### Hybrid Intelligence
- **Rule Engine**: Deterministic detection of correlations, outliers, and data quality issues
- **LLM Reasoning**: Natural language synthesis and strategic advice (Ollama)
- **Confidence Scoring**: 0.0 - 1.0 score for every insight based on statistical evidence

#### Actionable Output
- **Insights**: Clear, business-focused observations (e.g., "High churn in Tier 3 users")
- **Recommendations**: Specific actions with estimated impact and timeline
- **Severity Classification**: Issues tagged as Low, Medium, High, or Critical

#### Enterprise Features
- **PII Detection**: Automatically masks sensitive data before LLM processing
- **Fallback Chain**: Gracefully degrades from LLM → Rules → Minimal if Ollama is offline
- **Cost Efficiency**: 100% local execution ($0.00 cost) using Llama 3

**Technology**:
- Ollama (llama3.1:8b) for reasoning
- Regex/Presidio for PII masking
- Statistical rule engine
- JSON-structured output

**Output Format**:
```json
{
  "metadata": { "processing_mode": "hybrid", "confidence": 0.92 },
  "insights": [
    {
      "text": "High correlation (0.85) between 'tenure' and 'loyalty_score'",
      "severity": "high",
      "confidence": 0.95
    }
  ],
  "recommendations": [
    {
      "action": "Consider feature selection to reduce multicollinearity",
      "priority": "medium"
    }
  ]
}
```

---

### [v0.6 — Feature Engineering Module ⭐ NEW](./ds_agent_v0_6/)

**Purpose**: Insight-driven feature creation and intelligent feature selection

**Capabilities**:

#### Insight-Driven Feature Engineering
- **Automatic Feature Creation**: Generates features from v0.5 insights (e.g., ratio features, interaction terms)
- **Domain-Aware Transformations**: Smart encoding based on column characteristics
- **Polynomial Features**: Automatic polynomial feature generation for key variables

#### Three-Stage Feature Selection
- **Filter Stage**: Variance threshold, correlation-based filtering
- **Embedded Stage**: L1/L2 regularization, tree-based importance
- **Wrapper Stage**: Recursive feature elimination (RFE)

**Key Features**:
- **Smart Categorical Encoding**: One-hot for low cardinality, target encoding for high cardinality
- **Configurable Pipelines**: Customizable feature engineering workflows
- **Integration with v0.5**: Automatically consumes insights to drive feature creation

**Technology**:
- scikit-learn for feature selection
- Pandas for transformations
- NumPy for numerical operations

---

### [v0.7 — AutoML Core Module ⭐ NEW](./ds_agent_v0_7/)

**Purpose**: End-to-end automated machine learning with intelligent model selection

**Capabilities**:

#### Problem Detection & Data Splitting
- **Problem Type Detection**: Auto-detect classification, regression, time-series
- **Smart Data Splitting**: Stratified splits for classification, temporal splits for time-series

#### Meta-Learning & Model Selection
- **Meta-Learner**: Warm-start recommendations based on dataset characteristics
- **Curated Model Pool**: Kaggle-winning algorithms (XGBoost, LightGBM, CatBoost, Random Forest)

#### Training & Optimization
- **Two-Stage Training**: Baseline models + Optuna hyperparameter tuning
- **Voting Ensemble**: Automatic ensemble of top-performing models
- **Cross-Validation**: Configurable k-fold validation strategies

#### Explainability
- **SHAP Integration**: Feature importance and model explanations
- **Permutation Importance**: Model-agnostic feature rankings
- **Decision Boundaries**: Visualization for classification tasks

**Architecture**:
```
AutoML Pipeline
├── ProblemDetector      - Classification/Regression/Time-series detection
├── SmartDataSplitter    - Stratified/Temporal data splitting
├── MetaLearner          - Warm-start model recommendations
├── ModelPoolManager     - Curated algorithm pool
├── TwoStageTrainer      - Baseline + Optuna tuning
├── ModelEvaluator       - Performance metrics & ensemble
└── ExplainabilityEngine - SHAP & feature importance
```

**Technology**:
- Optuna for hyperparameter optimization
- XGBoost, LightGBM, CatBoost, scikit-learn models
- SHAP for explainability
- MLflow for experiment tracking (optional)

---

### [v0.8 — RL Optimization Module ⭐ NEW](./ds_agent_v0_8/)

**Purpose**: Self-improving AutoML with reinforcement learning for intelligent decision-making

**Capabilities**:

#### Experience-Driven Learning
- **Experience Replay Buffer**: SARS (State-Action-Reward-State) storage for learning from past experiments
- **Persistent Memory**: Store and retrieve successful configurations across sessions

#### Intelligent Model Selection
- **Contextual Bandits**: Explore-exploit model selection based on dataset context
- **Upper Confidence Bound (UCB)**: Balances exploration of new models vs exploitation of proven performers

#### Sequential Optimization
- **Q-Learning Agent**: Learns optimal sequences of preprocessing and modeling decisions
- **State Encoding**: Encodes dataset characteristics as RL states
- **Reward Shaping**: Custom rewards based on model performance and training time

#### RL-Optimized AutoML
- **Orchestrated Pipeline**: RL agents control the full AutoML workflow
- **Continuous Improvement**: Models improve over time as more experiments are run
- **Transfer Learning**: Knowledge transfer between similar datasets

**Architecture**:
```
RL-Optimized AutoML
├── ExperienceReplayBuffer - Stores SARS tuples for learning
├── ContextualBanditAgent  - Model selection with UCB exploration
├── QLearningAgent         - Sequential decision optimization
└── RLOptimizedAutoML      - Full pipeline orchestration with RL
```

**Key Features**:
- **Epsilon-Greedy Exploration**: Configurable exploration vs exploitation
- **Discount Factor Tuning**: Adjustable future reward considerations
- **Batch Learning**: Efficient training from experience batches

**Technology**:
- NumPy for RL computations
- JSON for experience persistence
- Integration with v0.7 AutoML components

---

## ✨ Key Features

### Deterministic Quality Assessment
- Mathematical scoring algorithm (0-100 scale)
- Reproducible results (same input = same output)
- Transparent penalty system
- No randomness or ML-based decisions

### Comprehensive Issue Detection
- Missing data (critical/high/moderate thresholds)
- Duplicate rows
- Constant and near-constant columns
- Mixed-type columns
- High-cardinality categoricals
- Likely identifier columns
- Outliers (IQR method)
- Text noise (whitespace, case inconsistencies)
- Invalid numeric ranges

### Safe Automated Cleaning
- Never modifies original data (always works on copies)
- Conservative defaults (high-cardinality not dropped by default)
- Explicit action logging
- Before/after quality score comparison
- Re-analysis of cleaned data

### Advanced Statistical Analysis (v0.4)
- **Univariate**: Distribution characterization, outlier detection, normality testing
- **Bivariate**: Multiple correlation methods, statistical significance tests
- **Multivariate**: Dimensionality reduction (PCA), clustering analysis
- **Specialized**: Time series, geographic, text analysis (extensible)

### AI-Powered Insights (v0.4)
- LLM-generated natural language explanations
- Context-aware hypothesis generation
- Business-focused insight prioritization
- Actionable recommendations

### Historical Context
- Persistent memory using Mem0 + Qdrant
- Historical dataset comparison
- Quality trend detection
- Recurring issue identification

### Human-Readable Reports
- LLM-generated explanations (Ollama/Llama3)
- Severity-based issue grouping
- Action logs with detailed descriptions
- Before/after quality metrics
- Comprehensive EDA reports with insights and hypotheses

---

## 🎓 Design Principles

### 1. Deterministic Logic
- **No Hallucinations**: All quality metrics are mathematically computed
- **Reproducibility**: Same dataset always gets same score
- **Transparency**: All scoring logic visible in code
- **Trust**: Users can verify calculations

### 2. LLM Only for Explanation & Insight
- **Separation of Concerns**: Computation vs. Communication
- **Reliability**: Core functionality works even if LLM fails
- **Control**: Prevents LLM from making decisions
- **Debugging**: Easier to debug deterministic code

### 3. Conservative Cleaning
- **Safe by Default**: Only applies transformations with clear safety guarantees
- **No Data Loss Without Logging**: Every action is tracked
- **Reversible in Concept**: Full audit trail enables reconstruction
- **User Control**: Multiple cleaning modes (conservative/standard/aggressive)

### 4. Complete Audit Trail
- **Action Logging**: Every cleaning operation is recorded
- **Before/After Metrics**: Quality scores tracked at each stage
- **Detailed Reports**: Comprehensive cleaning reports with statistics
- **Export Capabilities**: Cleaned data and logs can be exported

### 5. Modular Architecture
- **Versioned Evolution**: Each version builds on previous
- **Isolated Components**: Quality detection, cleaning, analysis are separate
- **Extensible**: Easy to add new cleaning rules or analyzers
- **Testable**: Each module can be tested independently

---

## 📁 Folder Structure

```
DS_agent/
│
├── README.md                          # This file (main project documentation)
├── pipeline_runner.py                 # 🚀 Unified pipeline runner (v0.1→v0.2→v0.3→v0.4)
├── requirements                       # Global dependencies
│
├── datasets/                          # Sample datasets for testing
│   ├── synthetic_dirty_data.csv
│   ├── synthetic_dirty_data_cleaned.csv
│   └── ...
│
├── pipeline_outputs/                  # 📊 Unified pipeline outputs (auto-created)
│   ├── eda_outputs/                   # EDA reports from v0.4
│   └── pipeline_summary_*.json        # Pipeline execution summaries
│
├── ds_agent_v0_1/                     # Version 0.1: Data Profiler
│   ├── ds_agent.py                    # Core profiler implementation
│   ├── test_agent.py                  # Test suite
│   ├── requirements                   # Dependencies
│   └── README.md                      # Version-specific docs
│
├── ds_agent_v0_2/                     # Version 0.2: Quality Gatekeeper
│   ├── main.py                        # Entry point and CLI
│   ├── config.py                      # All thresholds and weights
│   │
│   ├── agents/                        # Agent modules
│   │   ├── master_agent.py            # Pipeline orchestrator
│   │   └── quality_agent.py           # Core quality analysis engine
│   │
│   ├── llm/                           # LLM integration
│   │   └── llama_client.py            # Ollama client for explanations
│   │
│   ├── memory/                        # Memory management
│   │   ├── memory_manager.py          # Persistent storage (Mem0)
│   │   └── check_memory.py            # Memory inspection utility
│   │
│   ├── reports/                       # Reporting modules
│   │   ├── comparison.py              # Historical dataset comparison
│   │   └── trends.py                  # Trend detection
│   │
│   └── README.md                      # Version-specific docs
│
├── ds_agent_v0.3/                     # Version 0.3: Auto Remediation Engine
│   ├── test_v03_pipeline.py           # Complete usage examples
│   ├── stress_test_generator.py       # Synthetic dirty data generator
│   ├── config.py                      # Configuration (inherits from v0.2)
│   │
│   ├── agents/                        # Agent modules
│   │   ├── quality_agent.py           # v0.2 quality analyzer (shared)
│   │   └── master_agent_v3.py         # v0.2 + v0.3 integrated pipeline
│   │
│   ├── v0_3/                          # v0.3 core modules
│   │   ├── auto_cleaner.py            # Main cleaning orchestration engine
│   │   ├── cleaning_rules.py          # Individual cleaning operations
│   │   └── cleaning_report.py         # Report builder
│   │
│   ├── README_v03.md                  # Version-specific docs
│   └── VERIFICATION_REPORT.md         # Implementation verification
│
├── ds_agent_v0_4/                     # Version 0.4: Automated EDA Agent ⭐
│   ├── DELIVERY_SUMMARY.md            # Implementation summary
│   │
│   ├── examples/
│   │   └── run_eda_pipeline.py        # Complete demo script
│   │
│   ├── modules/
│   │   └── v0_4_eda_agent/
│   │       ├── config/                # Configuration modules
│   │       │   ├── eda_config.py      # Main EDA configuration
│   │       │   └── llm_config.py      # LLM settings & prompts
│   │       │
│   │       ├── core/                  # Core orchestration
│   │       │   ├── base_agent.py      # Abstract base for agents
│   │       │   └── eda_controller.py  # Main orchestrator
│   │       │
│   │       ├── agents/                # Intelligence layer
│   │       │   ├── context_agent.py   # Context processing
│   │       │   ├── profiling_summary_agent.py  # v0.1-v0.3 integration
│   │       │   ├── hypothesis_generator_agent.py  # LLM hypotheses
│   │       │   ├── insight_narrator_agent.py  # LLM narratives
│   │       │   └── insight_prioritizer.py  # Insight ranking
│   │       │
│   │       ├── analyzers/             # Statistical analysis
│   │       │   ├── base_analyzer.py   # Abstract base
│   │       │   ├── univariate_analyzer.py  # Single variable
│   │       │   ├── bivariate_analyzer.py   # Relationships
│   │       │   ├── multivariate_analyzer.py  # PCA, clustering
│   │       │   └── specialized/
│   │       │       └── time_series_analyzer.py  # Temporal
│   │       │
│   │       ├── validators/
│   │       │   └── guardrails_validator.py  # Sanity checks
│   │       │
│   │       ├── utils/
│   │       │   └── llm_client.py      # Ollama integration
│   │       │
│   │       └── README.md              # Module documentation
│   │
│   └── requirements.txt               # Dependencies
│
├── ds_agent_v0_5/                     # Version 0.5: Insights & Recommendations
│   └── ...
│
├── ds_agent_v0_6/                     # Version 0.6: Feature Engineering ⭐
│   ├── __init__.py                    # Module exports
│   ├── feature_engineering/
│   │   ├── insight_driven_creator.py  # Insight-driven feature creation
│   │   └── feature_selector.py        # Three-stage feature selection
│   └── tests/
│
├── ds_agent_v0_7/                     # Version 0.7: AutoML Core ⭐
│   ├── __init__.py                    # Module exports
│   ├── automl/
│   │   ├── problem_detector.py        # Problem type detection
│   │   ├── data_splitter.py           # Smart data splitting
│   │   ├── meta_learner.py            # Meta-learning recommendations
│   │   ├── model_pool.py              # Curated model pool
│   │   ├── trainer.py                 # Two-stage training
│   │   ├── evaluator.py               # Model evaluation & ensembling
│   │   └── explainability.py          # SHAP & feature importance
│   └── tests/
│
├── ds_agent_v0_8/                     # Version 0.8: RL Optimization ⭐
│   ├── __init__.py                    # Module exports
│   ├── rl/
│   │   ├── experience_buffer.py       # Experience replay buffer
│   │   ├── contextual_bandit.py       # Contextual bandit model selection
│   │   ├── q_learning_agent.py        # Q-learning for sequential decisions
│   │   └── rl_automl.py               # RL-optimized AutoML orchestration
│   └── tests/
│
├── infrastructure/                    # Shared infrastructure
│   └── ...
│
├── autonomous_executor.py             # 🚀 Autonomous end-to-end execution
├── main_automl_pipeline.py            # AutoML pipeline integration
├── main_pipeline_integrated.py        # Complete integrated pipeline
├── Dockerfile                         # Container deployment
├── docker-compose.yml                 # Multi-container orchestration
│
└── venv/                              # Python virtual environment
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Ollama installed and running
- Required Python packages (see installation)

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/sudhanva777/AI-Data-Science-Employee.git
cd AI-Data-Science-Employee
```

2. **Create virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

3. **Install dependencies**:
```bash
pip install pandas numpy mem0 ollama qdrant-client scikit-learn scipy
```

4. **Install and start Ollama**:
```bash
# Install Ollama from https://ollama.ai
# Start Ollama server
ollama serve

# Pull required models
ollama pull llama3:8b
ollama pull nomic-embed-text
```

### Usage Examples

#### 🚀 Unified Pipeline Runner (Recommended)

**Fully automated end-to-end pipeline** - processes all CSV files in `datasets/` folder:

```bash
# From project root
python pipeline_runner.py
```

This automatically:
- ✅ Discovers all raw CSV files in `datasets/` (excludes `*_cleaned.csv`)
- ✅ Runs v0.2 quality analysis
- ✅ Performs v0.3 auto-cleaning
- ✅ Saves cleaned files as `<name>_cleaned.csv`
- ✅ Runs v0.4 EDA on cleaned data
- ✅ Generates comprehensive reports in `pipeline_outputs/`

**No configuration needed** - just drop your CSV files in `datasets/` and run!

> [!TIP]
> **Enable v0.5 Insights**: To include the new v0.5 Insights Agent (requires Ollama), add the flag:
> ```bash
> python pipeline_runner.py --run_v05
> ```

---

#### Individual Version Usage

##### v0.1 — Data Profiling
```bash
cd ds_agent_v0_1
python test_agent.py
```

##### v0.2 — Quality Analysis
```bash
cd ds_agent_v0_2
python main.py ../datasets/your_data.csv
```

##### v0.3 — Complete Pipeline (Quality + Auto-Cleaning)
```bash
cd ds_agent_v0.3
python test_v03_pipeline.py
```

##### v0.4 — Automated EDA
```bash
cd ds_agent_v0_4
python examples/run_eda_pipeline.py
```


#### Programmatic Usage

##### Option 1: Unified Pipeline (Recommended)
```python
from pipeline_runner import UnifiedPipeline

# Initialize pipeline
pipeline = UnifiedPipeline()

# Process all CSV files in datasets/ automatically
results = pipeline.run_automated_pipeline(
    cleaning_mode='standard',      # 'conservative', 'standard', or 'aggressive'
    eda_depth='comprehensive'      # 'quick', 'standard', or 'comprehensive'
)

# Access results
print(f"Processed {results['successful']} files successfully")
for file_result in results['file_results']:
    if file_result['success']:
        print(f"✅ {file_result['filename']}: Score {file_result['final_score']}/100")
```

##### Option 2: Individual Components (Advanced)
```python
from ds_agent_v0_4.modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext
import pandas as pd

# Load cleaned data (from v0.3)
df = pd.read_csv("cleaned_data.csv")

# Define business context
context = AnalysisContext(
    domain="banking",
    project_goal="predict customer churn and identify key drivers",
    target_variable="churned",
    kpis=["churned", "revenue", "tenure"],
    time_column="signup_date"
)

# Configure EDA
config = EDAConfig(
    analysis_depth="comprehensive",
    generate_hypotheses=True,
    generate_narratives=True,
    enable_clustering=True
)

# Run EDA
controller = EDAControllerAgent(config=config)
report = controller.execute(data=df, context=context)

# Access results
print(f"Generated {len(report['hypotheses'])} hypotheses")
print(f"Generated {len(report['insights'])} insights")
print(f"Quality Score: {report['profile_summary']['quality_score']}")
```


---

## 📊 Example Results

### Complete Pipeline: v0.2 → v0.3 → v0.4

**Input Dataset**:
- 1,000 rows × 14 columns (customer churn data)
- 25% missing values in `salary`
- 60% missing values in `department`
- 50 duplicate rows
- Mixed-type columns

**v0.2 Quality Analysis**:
```
Quality Score: 70.6 / 100
Verdict: ⚠️ USABLE BUT CLEAN FIRST

Issues Detected:
- CRITICAL: department (60% missing)
- HIGH: salary (25% missing)
- MEDIUM: 50 duplicate rows
- MEDIUM: constant_col (constant value)
- MEDIUM: mixed_year (mixed types)
```

**v0.3 Auto-Cleaning**:
```
Quality Score: 90.2 / 100 (+19.6 improvement)
Verdict: ✅ ANALYSIS-READY

Actions Performed:
1. Removed 50 duplicate rows
2. Dropped column 'constant_col'
3. Dropped column 'department' (60% missing)
4. Imputed 250 values in 'salary' with median
5. Converted 'mixed_year' to numeric
6. Normalized 234 text values
```

**v0.4 EDA Results** (NEW):
```
Execution Time: 47.15 seconds

Generated Insights (6):
1. "Active members who churn are significantly less likely to have been 
   active within the past 30 days, suggesting engagement is a key driver"
2. "Customers with tenure < 6 months show 3x higher churn rate"
3. "Strong negative correlation (-0.72) between account_balance and churn"
...

Generated Hypotheses (6):
1. Customers who have experienced recent changes in financial situation 
   are more likely to churn
2. Geographic location may influence churn patterns due to regional 
   competition
3. Product usage frequency is inversely related to churn probability
...

Warnings:
- Class imbalance detected: 85% non-churned vs 15% churned
- Consider stratified sampling for modeling
```

---

## 🔮 Future Roadmap

### v0.9 — API & Web Interface
- RESTful API endpoints (FastAPI)
- Web dashboard for dataset upload
- Real-time quality monitoring
- Batch processing API
- Scheduled pipeline execution

### v1.0 — Production Deployment
- Kubernetes deployment manifests
- Horizontal scaling support
- Advanced monitoring & alerting
- Integration with cloud data warehouses (Snowflake, BigQuery)
- Export to multiple formats (Parquet, JSON, Excel)

### v1.1+ — Advanced Features
- Custom rule definition interface
- Real-time streaming data support
- Multi-tenant architecture
- Active learning for continuous improvement
- Integration with MLOps platforms (MLflow, Kubeflow)

---

## 🛠 Technical Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical operations
- **SciPy**: Statistical computations
- **scikit-learn**: Machine learning algorithms (PCA, clustering)

### AI/ML Components
- **Ollama**: Local LLM inference
  - llama3:8b for hypothesis generation and insights
  - nomic-embed-text for embeddings
- **LLM Integration**: Template-based prompting with fallback modes

### Memory & Storage
- **Mem0**: Memory management library
- **Qdrant**: Local file-based vector database
- **JSON**: Structured report storage

### Architecture Patterns
- **Modular Agent Architecture**: Separated concerns (profiling, quality, cleaning, analysis)
- **Deterministic Rule Engine**: Mathematical quality scoring
- **Pipeline Orchestration**: Controller agents coordinate all components
- **Strategy Pattern**: Swappable analyzers and LLM backends

---

## 🤝 Contributing

This is a production-style data science automation system. Contributions should:

1. **Maintain Determinism**: All quality checks and cleaning operations must be deterministic
2. **Follow Design Principles**: Adhere to the five core principles
3. **Add Tests**: New features should include test cases
4. **Update Documentation**: Keep README and version-specific docs up to date
5. **Preserve Backward Compatibility**: New versions should not break existing functionality

### Adding New Analyzers (v0.4)

1. Create analyzer in `ds_agent_v0_4/modules/v0_4_eda_agent/analyzers/`
2. Inherit from `BaseAnalyzer`
3. Implement `execute()` method returning `AnalysisResult`
4. Register in `EDAControllerAgent`
5. Update documentation

### Adding New Cleaning Rules (v0.3)

1. Add rule implementation to `ds_agent_v0.3/v0_3/cleaning_rules.py`
2. Integrate rule into `auto_cleaner.py` cleaning pipeline
3. Update `cleaning_report.py` if new action types are needed
4. Add tests and update documentation

### Adding New Quality Checks (v0.2)

1. Add check method to `ds_agent_v0_2/agents/quality_agent.py`
2. Update scoring weights in `config.py` if needed
3. Add issue type to cleaning pipeline if auto-remediation is desired
4. Update documentation

---

## 📄 License

MIT License - See LICENSE file for details

---

## 📞 Support

For issues, questions, or contributions, please [open an issue](https://github.com/sudhanva777/AI-Data-Science-Employee/issues) or contact the maintainers.

---


**Version**: 0.8  
**Last Updated**: February 7, 2026  
**Status**: ✅ Production-Ready (Full AutoML + RL Optimization)

---

*This project demonstrates real-world data platform practices used in ML pipelines, data reliability engineering, and automated data quality tools. It reflects strong skills in data engineering, system design, automation, statistical analysis, and applied AI architecture.*

