# AI Data Science Employee (AI DS Agent)

**Production-Grade Data Quality Validation & Auto-Cleaning System**

[![Version](https://img.shields.io/badge/version-0.3-blue.svg)](https://github.com/your-repo)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)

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

**AI Data Science Employee** is a production-style, modular AI system that automates data quality validation and remediation. The system simulates a real-world data reliability engineer by:

- **Detecting** data quality issues deterministically
- **Scoring** dataset readiness with mathematical precision
- **Automatically remediating** safe issues with full audit trails
- **Re-analyzing** cleaned data to measure improvement
- **Producing** comprehensive reports with before/after comparisons

The system follows enterprise-grade design principles: deterministic logic, modular architecture, conservative cleaning strategies, and complete traceability. LLMs are used exclusively for explanation generation—never for decision-making.

---

## 🏗️ Architecture Evolution

The project has evolved through three major versions, each building upon the previous:

### v0.1 — Data Profiler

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

### v0.2 — Quality Gatekeeper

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

### v0.3 — Auto Remediation Engine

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

**Cleaning Report Structure**:
```python
{
    'original_shape': (rows, cols),
    'cleaned_shape': (rows, cols),
    'rows_removed': int,
    'columns_removed': ['col1', 'col2'],
    'columns_imputed': ['col3', 'col4'],
    'excluded_from_analysis': ['id_col'],
    'flagged_for_review': ['high_card_col'],
    'actions_log': [
        "Removed 18 duplicate rows",
        "Dropped column X (60% missing)",
        "Imputed 45 missing values in 'price' with median (42000)",
        "Removed 12 outliers in 'age' (IQR bounds: 18.0 to 65.0)",
        "Normalized 234 text values in 'department' (strip + lowercase)",
        "Set 5 out-of-range values in 'age' to NaN (valid range: 0 to 120)"
    ],
    'before_score': 68.2,
    'after_score': 92.5,
    'quality_improvement': +24.3,
    'cleaned_df': pandas.DataFrame
}
```

**Technology**:
- Inherits all v0.2 capabilities
- Modular cleaning rules architecture
- Deterministic cleaning operations
- Full audit trail for all actions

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

### Advanced Cleaning Rules
- **IQR Outlier Removal**: Statistical outlier detection and removal
- **Text Normalization**: Whitespace stripping and case normalization
- **Range Validation**: Marks out-of-range numeric values as NaN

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

---

## 🎓 Design Principles

### 1. Deterministic Logic
- **No Hallucinations**: All quality metrics are mathematically computed
- **Reproducibility**: Same dataset always gets same score
- **Transparency**: All scoring logic visible in code
- **Trust**: Users can verify calculations

### 2. LLM Only for Explanation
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
- **Isolated Components**: Quality detection, cleaning, reporting are separate
- **Extensible**: Easy to add new cleaning rules or quality checks
- **Testable**: Each module can be tested independently

---

## 📁 Folder Structure

```
DS_agent/
│
├── README.md                          # This file (main project documentation)
│
├── datasets/                          # Sample datasets for testing
│   ├── synthetic_dirty_data.csv
│   ├── synthetic_dirty_data_cleaned.csv
│   ├── Reservoir_NameBasin_RegionLocatio.csv
│   └── ...
│
├── ds_agent_v0.1/                     # Version 0.1: Data Profiler
│   ├── ds_agent.py                    # Core profiler implementation
│   ├── test_agent.py                  # Test suite
│   ├── requirements                   # Dependencies
│   └── README.md                      # Version-specific docs
│
├── ds_agent_v0.2/                     # Version 0.2: Quality Gatekeeper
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
│   ├── qdrant_data/                   # Vector database storage (auto-generated)
│   │   └── collection/
│   │       └── ds_agent_memory/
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
│   │   ├── __init__.py
│   │   ├── auto_cleaner.py            # Main cleaning orchestration engine
│   │   ├── cleaning_rules.py          # Individual cleaning operations
│   │   └── cleaning_report.py         # Report builder
│   │
│   ├── README_v03.md                  # Version-specific docs
│   └── VERIFICATION_REPORT.md         # Implementation verification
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
git clone <repository-url>
cd DS_agent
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
pip install pandas numpy mem0 ollama qdrant-client
```

4. **Install and start Ollama**:
```bash
# Install Ollama from https://ollama.ai
# Start Ollama server
ollama serve

# Pull required models
ollama pull llama3
ollama pull nomic-embed-text
```

### Usage Examples

#### v0.1 — Data Profiling
```bash
cd ds_agent_v0.1
python test_agent.py
```

#### v0.2 — Quality Analysis
```bash
cd ds_agent_v0.2
python main.py ../datasets/your_data.csv
```

#### v0.3 — Complete Pipeline (Quality + Auto-Cleaning)
```bash
cd ds_agent_v0.3
python test_v03_pipeline.py
```

#### Programmatic Usage (v0.3)
```python
import pandas as pd
from agents.quality_agent import QualityAnalyzer
from v0_3.auto_cleaner import AutoCleaner

# Load data
df = pd.read_csv("dataset.csv")

# Run quality check (v0.2)
analyzer = QualityAnalyzer(df)
score, issues = analyzer.run()

# Auto-clean (v0.3)
cleaner = AutoCleaner(df, issues, score)
report = cleaner.clean()

# Access results
print(f"Quality: {report['before_score']} → {report['after_score']}")
df_cleaned = report['cleaned_df']
```

---

## 📊 Example Results

### Stress Test: Synthetic Dirty Dataset

**Input Dataset**:
- 1,000 rows × 7 columns
- 25% missing values in `salary`
- 60% missing values in `department`
- 50 duplicate rows
- 1 constant column
- Mixed-type column (`mixed_year`)
- High-cardinality column (`high_card_col`)

**Before Cleaning**:
```
Quality Score: 70.6 / 100
Verdict: ⚠️ USABLE BUT CLEAN FIRST

Issues Detected:
- CRITICAL: department (60% missing)
- HIGH: salary (25% missing)
- MEDIUM: 50 duplicate rows
- MEDIUM: constant_col (constant value)
- MEDIUM: mixed_year (mixed types)
- LOW: high_card_col (high cardinality)
```

**After Auto-Cleaning (Standard Mode)**:
```
Quality Score: 90.2 / 100
Verdict: ✅ ANALYSIS-READY

Actions Performed:
1. Removed 50 duplicate rows
2. Dropped column 'constant_col' (constant value: SAME)
3. Dropped column 'department' (60.0% missing)
4. Imputed 250 missing values in 'salary' with median (65000)
5. Converted 'mixed_year' to numeric (80% numeric-like, 200 non-numeric → NaN)
6. Excluded 'id' from statistical analysis (likely identifier)
7. Flagged 'high_card_col' for review (1000 unique values)

Quality Improvement: +19.6 points
```

**Cleaned Dataset**:
- 950 rows × 5 columns (after removing duplicates and dropping columns)
- 0% missing values (after imputation)
- All numeric columns properly typed
- Ready for statistical analysis

---

## 🔮 Future Roadmap

### v0.4 — Automated EDA Agent
- Automated exploratory data analysis
- Statistical summary generation
- Distribution analysis
- Correlation detection
- Automated visualization generation

### v0.5 — Schema Enforcement
- Schema validation against predefined templates
- Data type enforcement
- Constraint checking (foreign keys, unique constraints)
- Schema evolution tracking

### v0.6 — Data Drift Monitoring
- Statistical drift detection
- Distribution comparison over time
- Alert system for significant changes
- Automated drift reports

### v0.7 — API-Based Pipeline
- RESTful API endpoints
- Web interface for dataset upload
- Real-time quality monitoring dashboard
- Batch processing API

### v0.8+ — Advanced Features
- Custom rule definition interface
- ML-based anomaly detection (optional)
- Integration with data warehouses
- Export to multiple formats (Parquet, JSON, Excel)

---

## 🛠 Technical Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical operations

### AI/ML Components
- **Ollama**: Local LLM inference (Llama3 for explanations)
- **nomic-embed-text**: Text embeddings for memory search

### Memory & Storage
- **Mem0**: Memory management library
- **Qdrant**: Local file-based vector database

### Architecture Patterns
- **Modular Agent Architecture**: Separated concerns (quality, cleaning, reporting)
- **Deterministic Rule Engine**: Mathematical quality scoring
- **Pipeline Orchestration**: Master agent coordinates all components

---

## 🤝 Contributing

This is a production-style data reliability system. Contributions should:

1. **Maintain Determinism**: All quality checks and cleaning operations must be deterministic
2. **Follow Design Principles**: Adhere to the five core principles (deterministic, LLM-only-for-explanation, conservative cleaning, audit trail, modular)
3. **Add Tests**: New features should include test cases
4. **Update Documentation**: Keep README and version-specific docs up to date
5. **Preserve Backward Compatibility**: New versions should not break existing functionality

### Adding New Cleaning Rules

1. Add rule implementation to `ds_agent_v0.3/v0_3/cleaning_rules.py`
2. Integrate rule into `auto_cleaner.py` cleaning pipeline
3. Update `cleaning_report.py` if new action types are needed
4. Add tests and update documentation

### Adding New Quality Checks

1. Add check method to `ds_agent_v0.2/agents/quality_agent.py`
2. Update scoring weights in `config.py` if needed
3. Add issue type to cleaning pipeline if auto-remediation is desired
4. Update documentation

---

## 📄 License

[Add your license information here]

---

## 📞 Support

For issues, questions, or contributions, please [open an issue](https://github.com/your-repo/issues) or contact the maintainers.

---

**Version**: 0.3  
**Last Updated**: January 2026  
**Status**: ✅ Production-Ready

---

*This project demonstrates real-world data platform practices used in ML pipelines, data reliability engineering, and automated data quality tools. It reflects strong skills in data engineering, system design, automation, and applied AI architecture.*
