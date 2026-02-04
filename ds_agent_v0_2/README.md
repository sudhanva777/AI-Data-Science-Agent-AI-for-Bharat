# AI Data Science Employee v0.2 - Complete Documentation

> [!NOTE]
> **Unified Pipeline Available**: This module is a core component of the [Unified Pipeline](../README.md#unified-pipeline-runner-recommended). While it can be run independently, we recommend using `pipeline_runner.py` in the root directory for the complete workflow.

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture & Design Philosophy](#architecture--design-philosophy)
3. [Folder Structure](#folder-structure)
4. [Module Documentation](#module-documentation)
5. [How It Works](#how-it-works)
6. [Usage Guide](#usage-guide)
7. [Configuration](#configuration)
8. [Dependencies](#dependencies)

---

## 🎯 Project Overview

**AI Data Science Employee v0.2** is a production-grade data quality analysis system that automatically evaluates CSV datasets and provides comprehensive quality reports. The system follows a strict philosophy: **"Compute facts, not opinions"** - all quality assessments are deterministic and rule-based, with LLM used only for explanation, never for decision-making.

### Key Features
- ✅ **Deterministic Quality Scoring**: Rule-based analysis with configurable thresholds
- 📊 **Comprehensive Issue Detection**: Missing data, duplicates, constant columns, mixed types, high cardinality, and more
- 📈 **Historical Comparison**: Tracks and compares datasets over time
- 🔍 **Trend Detection**: Identifies quality trends across multiple analyses
- 💾 **Persistent Memory**: Stores analysis history using Mem0 and Qdrant
- 🤖 **LLM Explanations**: Uses Ollama (Llama3) for human-readable explanations

---

## 🏗️ Architecture & Design Philosophy

### Core Principles
1. **Compute facts, not opinions** - All quality metrics are mathematically computed
2. **LLM explains, never decides** - Language models only generate explanations, never make decisions
3. **Memory observes, never controls** - Historical data informs but doesn't override current analysis

### System Flow
```
CSV Input → Master Agent → Quality Analyzer → Scoring Engine
                ↓
         Memory Manager (stores results)
                ↓
         Comparison & Trends (historical analysis)
                ↓
         LLM Client (generates explanation)
                ↓
         Final Report (structured output)
```

---

## 📁 Folder Structure

```
ds_agent_v0.2/
│
├── main.py                    # Entry point and CLI interface
├── config.py                  # All thresholds, weights, and system constants
│
├── agents/                    # Agent modules
│   ├── __init__.py           # Package initialization
│   ├── master_agent.py       # Pipeline orchestrator
│   └── quality_agent.py       # Core quality analysis engine
│
├── llm/                       # LLM integration
│   ├── __init__.py           # Package initialization
│   └── llama_client.py       # Ollama client for explanations
│
├── memory/                    # Memory management
│   ├── __init__.py           # Package initialization
│   ├── memory_manager.py     # Persistent storage using Mem0
│   └── check_memory.py       # Utility script to inspect memory
│
├── reports/                   # Reporting modules
│   ├── __init__.py           # Package initialization
│   ├── comparison.py         # Historical dataset comparison
│   └── trends.py             # Trend detection across analyses
│
├── qdrant_data/              # Vector database storage (auto-generated)
│   ├── meta.json             # Qdrant metadata
│   └── collection/           # Vector collections
│       └── ds_agent_memory/  # Stored analysis memories
│
└── __pycache__/              # Python bytecode cache (auto-generated)
```

---

## 📚 Module Documentation

### Root Level Files

#### `main.py`
**Purpose**: Entry point and command-line interface for the application

**Key Functions**:
- `validate_csv_path(path: str)`: Validates and normalizes CSV file paths (supports absolute and relative paths)
- `main()`: Parses command-line arguments and orchestrates the analysis pipeline

**Features**:
- Single file mode: `python main.py <path_to_csv>`
- Batch mode: `python main.py --batch <csv1> <csv2> <csv3>`
- Custom user ID: `python main.py <csv> --user-id <custom_id>`
- Comprehensive error handling with helpful file search suggestions

**Usage Examples**:
```bash
python main.py data.csv
python main.py ../datasets/data.csv
python main.py "D:\\full\\path\\to\\data.csv"
python main.py data.csv --user-id project_alpha
python main.py --batch data1.csv data2.csv data3.csv
```

---

#### `config.py`
**Purpose**: Centralized configuration for all thresholds, weights, and system constants

**Configuration Sections**:

1. **THRESHOLDS**: Data quality detection thresholds
   - `missing_critical`: 50%+ missing = critical issue
   - `missing_high`: 30-50% missing = high severity
   - `missing_moderate`: 10-30% missing = moderate
   - `cardinality_ratio`: 0.50 (unique/total ratio threshold)
   - `near_constant_ratio`: 0.95 (mode frequency for near-constant detection)
   - `outlier_pct`: 0.05 (5% outliers threshold)
   - `duplicate_threshold`: 0.01 (1% duplicate rows threshold)

2. **SCORE_WEIGHTS**: Penalty weights for quality scoring
   - `missing_pct`: -0.5 per 1% missing data
   - `duplicate_pct`: -1.0 per 1% duplicates
   - `constant`: -5 per constant column
   - `high_cardinality`: -3 per high-cardinality column
   - `mixed_types`: -7 per mixed-type column
   - `likely_identifier`: -2 per likely ID column

3. **VERDICT_THRESHOLDS**: Score-based verdict classification
   - `analysis_ready`: Score >= 70 with no critical issues
   - `not_ready`: Score < 50 = not analysis-ready

4. **MEMORY_CONFIG**: Memory management settings
   - `user_id`: System-level memory identifier
   - `max_history`: Maximum datasets to track (50)
   - `enable_persistence`: Enable cross-session memory

5. **LLM_CONFIG**: Language model settings
   - `model`: 'llama3'
   - `temperature`: 0.2 (low for deterministic explanations)
   - `top_p`: 0.9
   - `max_tokens`: 500

6. **COMPARISON_THRESHOLDS**: Historical comparison settings
   - `significant_score_change`: ±10 points = significant change
   - `trend_window`: 5 (look at last 5 datasets for trends)
   - `degradation_threshold`: -15 points = degrading trend
   - `improvement_threshold`: +15 points = improving trend

---

### `agents/` Folder

#### `agents/master_agent.py`
**Purpose**: Pipeline orchestrator that coordinates all components

**Class**: `MasterAgent`

**Key Methods**:
- `__init__(user_id: str)`: Initializes memory manager, LLM client, and trend detector
- `analyze_csv(csv_path: str) -> dict`: Complete analysis pipeline for a single CSV file
  - Validates file existence
  - Loads CSV using pandas
  - Runs quality analysis (deterministic)
  - Retrieves historical context
  - Performs comparison and trend detection
  - Generates LLM explanation
  - Stores results in memory
  - Returns structured results dictionary
- `batch_analyze(csv_paths: list) -> list`: Analyzes multiple CSV files sequentially
- `_display_issues(issues: list)`: Displays issues grouped by severity

**Responsibilities**:
- Orchestrates the entire analysis workflow
- Coordinates between Quality Analyzer, Memory Manager, LLM Client, and Report Generators
- Formats and displays results to console
- Manages batch processing

**Output Structure**:
```python
{
    'dataset_name': str,
    'score': float,
    'verdict': str,
    'n_rows': int,
    'n_cols': int,
    'issues': List[Dict],
    'critical_count': int,
    'high_count': int,
    'medium_count': int,
    'low_count': int,
    'comparison': str,
    'trends': str,
    'explanation': str
}
```

---

#### `agents/quality_agent.py`
**Purpose**: Core computational engine for data quality analysis

**Class**: `QualityAnalyzer`

**Key Methods**:

1. **Quality Check Methods** (all deterministic):
   - `check_missing()`: Detects missing values at column level
     - Flags columns with 50%+, 30-50%, or 10-30% missing data
   - `check_duplicates()`: Detects duplicate rows
     - Flags if duplicate percentage >= 1%
   - `check_constant_columns()`: Detects columns with single unique value
     - Zero variance columns provide no information
   - `check_high_cardinality()`: Detects categorical columns with excessive unique values
     - Flags if unique count > 50 AND unique ratio > 50%
   - `check_mixed_types()`: Detects columns with mixed numeric/text patterns
     - Uses numeric dominance ratio (20-80% numeric = ambiguous)
   - `check_likely_identifiers()`: Detects numeric columns likely to be IDs
     - Only checks datasets with 1000+ rows to avoid false positives
     - Flags if uniqueness > 90%

2. **Scoring Engine**:
   - `compute_score() -> float`: Calculates data quality score (0-100)
     - Starts at 100.0
     - Applies global penalties (missing data, duplicates)
     - Applies per-column penalties (constant, high cardinality, mixed types, IDs)
     - Avoids double-penalizing the same issue
     - Returns max(0.0, rounded score)

3. **Execution**:
   - `run() -> Tuple[float, List[Dict]]`: Executes all quality checks and returns score + issues

**Helper Function**:
- `get_verdict(score: float, issues: List[Dict]) -> str`: Deterministic verdict classification
  - Returns: "❌ NOT ANALYSIS-READY", "⚠️ USABLE BUT CLEAN FIRST", or "✅ ANALYSIS-READY"

**Issue Structure**:
```python
{
    'column': str,              # Column name or 'DATASET' for global issues
    'issue_type': str,          # MISSING_HIGH, DUPLICATE_ROWS, CONSTANT, etc.
    'severity': str,            # CRITICAL, HIGH, MEDIUM, LOW
    'metric': str,              # Human-readable metric description
    'suggested_action': str     # Recommended action to fix
}
```

---

### `llm/` Folder

#### `llm/llama_client.py`
**Purpose**: LLM interface for generating human-readable explanations

**Class**: `LlamaClient`

**Key Methods**:
- `__init__()`: Initializes with LLM configuration from config.py
- `generate(prompt: str, system_message: Optional[str]) -> str`: 
  - Generates LLM response using Ollama
  - Handles import errors gracefully with fallback
  - Uses strict temperature (0.2) for deterministic explanations
- `explain_quality_report(...) -> str`: 
  - Generates explanation for quality report
  - Uses strict system message to prevent LLM from:
    - Praising datasets
    - Saying "looks good" or "generally clean"
    - Guessing domain/business context
    - Inventing metrics
    - Softening language
  - Returns 3-paragraph explanation: overall assessment, critical issues, next steps
- `explain_comparison(...) -> str`: 
  - Generates explanation for dataset comparison
  - All comparisons are pre-computed (LLM only verbalizes)
- `_fallback_response() -> str`: Returns fallback message when LLM unavailable

**Dependencies**:
- Requires `ollama` Python package
- Requires Ollama service running locally with `llama3` model pulled

**Philosophy**: LLM explains only, never decides. All quality metrics are computed deterministically before LLM sees them.

---

### `memory/` Folder

#### `memory/memory_manager.py`
**Purpose**: Manages persistent storage of dataset analysis history

**Class**: `MemoryManager`

**Key Methods**:
- `__init__(user_id: str)`: 
  - Configures Mem0 to use local Ollama (not OpenAI)
  - Sets up Qdrant vector store for embeddings
  - Falls back to in-memory storage if initialization fails
- `store_analysis(...) -> None`: 
  - Stores factual summary of dataset analysis
  - Creates timestamped summary with: dataset name, dimensions, score, verdict, issue counts
  - Stores in Mem0 or fallback storage
  - **NO raw data, NO LLM output, ONLY computed facts**
- `get_analysis_history(limit: int) -> List[str]`: 
  - Retrieves past dataset analysis summaries
  - Returns list of factual summaries only
- `search_similar_datasets(query: str) -> List[str]`: 
  - Searches for similar past analyses using vector similarity
  - Used for comparison and trend detection
- `parse_summary(summary: str) -> Optional[Dict]`: 
  - Parses stored summary back into structured data
  - Extracts: score, verdict, issue counts, dimensions
  - Used for comparison and trend analysis
- `get_recent_scores(limit: int) -> List[float]`: 
  - Extracts quality scores from recent analyses
  - Used for trend detection
- `clear_memory() -> None`: Clears all stored memories (use with caution)

**Storage Backend**:
- Uses **Mem0** library for memory management
- Uses **Qdrant** (local file-based) for vector storage
- Uses **Ollama** (nomic-embed-text) for embeddings
- Data stored in `qdrant_data/` directory

**Memory Format**:
```
[timestamp] Analyzed dataset 'name': rows × cols. Quality score: X/100. 
Verdict: verdict. Issues: X critical, Y high, Z total.
```

---

#### `memory/check_memory.py`
**Purpose**: Utility script to inspect stored memory

**Functionality**:
- Creates MemoryManager instance
- Retrieves and displays recent analysis history
- Shows recent quality scores
- Useful for debugging and verifying memory persistence

**Usage**:
```bash
python memory/check_memory.py
```

---

### `reports/` Folder

#### `reports/comparison.py`
**Purpose**: Deterministic comparison of current dataset against historical data

**Class**: `DatasetComparator`

**Key Methods**:
- `__init__(current_score: float, current_issues: List[Dict])`: Initializes with current analysis results
- `compare_to_history(past_summaries: List[Dict]) -> Dict`: 
  - Compares current dataset to past analyses
  - Computes: average past score, score delta, issue count deltas
  - Determines significance of changes
  - Returns structured comparison results
- `generate_comparison_text(comparison: Dict) -> str`: 
  - Converts comparison results to human-readable text
  - Pure formatting, no inference
  - Shows: score changes, issue count changes, significance flags
- `detect_recurring_issues(past_summaries: List[Dict]) -> List[str]`: 
  - Identifies issues that appear repeatedly across datasets
  - Rule-based detection only

**Comparison Structure**:
```python
{
    'has_history': bool,
    'datasets_compared': int,
    'current_score': float,
    'avg_past_score': float,
    'score_delta': float,
    'is_significant_change': bool,
    'score_range': {'min': float, 'max': float},
    'current_critical_issues': int,
    'avg_past_critical': float,
    'critical_delta': float,
    'current_high_issues': int,
    'avg_past_high': float,
    'high_delta': float
}
```

---

#### `reports/trends.py`
**Purpose**: Rule-based detection of data quality trends

**Class**: `TrendDetector`

**Key Methods**:
- `__init__()`: Initializes with trend detection thresholds from config
- `detect_trends(scores: List[float]) -> Dict`: 
  - Detects trends from historical quality scores
  - Uses sliding window (default: 5 datasets)
  - Computes: trend direction, score delta, volatility, statistics
  - Returns structured trend data
- `_classify_trend(score_delta: float) -> str`: 
  - Classifies trend: DEGRADING, IMPROVING, STABLE, or FLUCTUATING
  - Based on thresholds: -15 (degrading), +15 (improving), ±5 (stable)
- `_is_volatile(scores: List[float]) -> bool`: 
  - Detects if quality scores are volatile
  - Volatility = large swings (>20 points) between consecutive analyses
- `generate_trend_text(trend: Dict) -> str`: 
  - Converts trend data to human-readable text
  - Pure formatting, no inference
  - Shows: trend type, score statistics, volatility warnings, recommendations
- `detect_pattern_issues(...) -> List[str]`: 
  - Placeholder for future pattern detection
  - Would track specific issue types across multiple datasets

**Trend Structure**:
```python
{
    'has_trend': bool,
    'trend_type': str,              # DEGRADING, IMPROVING, STABLE, FLUCTUATING
    'score_delta': float,
    'avg_change_per_dataset': float,
    'is_volatile': bool,
    'datasets_analyzed': int,
    'avg_score': float,
    'score_range': float,
    'min_score': float,
    'max_score': float
}
```

---

## 🔄 How It Works

### Complete Analysis Pipeline

1. **Input Validation** (`main.py`)
   - User provides CSV path via command line
   - Path is validated (absolute/relative)
   - File existence is checked

2. **Data Loading** (`master_agent.py`)
   - CSV is loaded using pandas
   - Basic metadata extracted (rows, columns)

3. **Quality Analysis** (`quality_agent.py`)
   - All quality checks are executed:
     - Missing data detection
     - Duplicate row detection
     - Constant column detection
     - High cardinality detection
     - Mixed type detection
     - Likely identifier detection
   - Quality score is computed (0-100)
   - Verdict is determined (deterministic)

4. **Historical Context** (`memory_manager.py`)
   - Past analyses are retrieved from memory
   - Recent scores are extracted for trend analysis

5. **Comparison** (`comparison.py`)
   - Current dataset is compared to historical averages
   - Score deltas and issue count changes are computed
   - Significance of changes is determined

6. **Trend Detection** (`trends.py`)
   - Quality trends are detected from recent scores
   - Volatility is assessed
   - Trend type is classified

7. **LLM Explanation** (`llama_client.py`)
   - Structured prompt is built with all computed metrics
   - LLM generates human-readable explanation
   - Explanation is constrained to avoid invention

8. **Memory Storage** (`memory_manager.py`)
   - Factual summary is created
   - Summary is stored in persistent memory (Mem0 + Qdrant)
   - Enables future comparisons and trend analysis

9. **Report Generation** (`master_agent.py`)
   - All results are formatted and displayed
   - Structured dictionary is returned

### Data Flow Diagram

```
┌─────────────┐
│   CSV File  │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Master Agent   │
│  (Orchestrator) │
└──────┬──────────┘
       │
       ├─────────────────┐
       ▼                 ▼
┌──────────────┐  ┌──────────────┐
│   Quality    │  │   Memory     │
│   Analyzer   │  │   Manager    │
│              │  │              │
│  - Checks    │  │  - Store     │
│  - Scoring   │  │  - Retrieve │
│  - Verdict   │  │  - Search   │
└──────┬───────┘  └──────┬───────┘
       │                 │
       └────────┬────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
┌──────────────┐  ┌──────────────┐
│  Comparison  │  │    Trends    │
│              │  │              │
│  - History   │  │  - Detection │
│  - Deltas    │  │  - Volatility│
└──────┬───────┘  └──────┬───────┘
       │                 │
       └────────┬────────┘
                │
                ▼
       ┌──────────────┐
       │  LLM Client  │
       │              │
       │  - Explain   │
       │  - Format    │
       └──────┬───────┘
              │
              ▼
       ┌──────────────┐
       │ Final Report │
       │  (Console +  │
       │   Dict)      │
       └──────────────┘
```

---

## 📖 Usage Guide

### Basic Usage

**Single File Analysis**:
```bash
python main.py data.csv
```

**Relative Path**:
```bash
python main.py ../datasets/my_data.csv
```

**Absolute Path** (Windows):
```bash
python main.py "D:\Data\my_dataset.csv"
```

**Custom User ID** (for separate memory contexts):
```bash
python main.py data.csv --user-id project_alpha
```

### Batch Processing

**Multiple Files**:
```bash
python main.py --batch data1.csv data2.csv data3.csv
```

Batch mode processes files sequentially and provides a summary at the end.

### Checking Memory

**Inspect Stored Analyses**:
```bash
python memory/check_memory.py
```

This displays:
- Recent analysis summaries
- Recent quality scores
- Memory status

### Example Output

```
======================================================================
AI DATA SCIENCE EMPLOYEE v0.2 - DATA QUALITY REPORT
======================================================================

📊 Dataset: sales_data.csv
   Rows: 10,000 | Columns: 15

⚖️  QUALITY SCORE: 72.5/100
   VERDICT: ✅ ANALYSIS-READY

🔍 ISSUES DETECTED: 3

----------------------------------------------------------------------

HIGH (1):
  • customer_id: 95.2% unique values (likely ID)
    → Exclude from statistical analysis and modeling

MEDIUM (2):
  • product_category: 8,500 unique values (85.0% of rows)
    → Consider target encoding or dropping if likely ID
  • price: 15.2% missing
    → Impute with median/mode

----------------------------------------------------------------------

📈 HISTORICAL COMPARISON

Compared to 5 past datasets:

✓ Quality IMPROVED by 5.2 points (avg: 67.3 → current: 72.5)
  ⚠ This is a SIGNIFICANT change

Trend Analysis (5 recent datasets):

✓ Quality is IMPROVING (+8.3 points over period)

Score range: 64.2 - 72.5 (avg: 68.1)

----------------------------------------------------------------------

📝 ANALYSIS:

[LLM-generated explanation here...]

======================================================================
```

---

## ⚙️ Configuration

All configuration is centralized in `config.py`. Key settings:

### Adjusting Quality Thresholds

**Missing Data Thresholds**:
```python
THRESHOLDS = {
    'missing_critical': 0.50,    # 50%+ = critical
    'missing_high': 0.30,         # 30-50% = high
    'missing_moderate': 0.10,     # 10-30% = moderate
}
```

**Cardinality Detection**:
```python
'cardinality_ratio': 0.50,        # Unique/total ratio
'cardinality_absolute': 50,       # Minimum unique count
```

### Adjusting Scoring Weights

**Penalty Weights**:
```python
SCORE_WEIGHTS = {
    'missing_pct': 0.5,           # -0.5 per 1% missing
    'duplicate_pct': 1.0,         # -1.0 per 1% duplicates
    'constant': 5,                # -5 per constant column
    'high_cardinality': 3,        # -3 per high-cardinality column
    'mixed_types': 7,             # -7 per mixed-type column
    'likely_identifier': 2,       # -2 per likely ID column
}
```

### Adjusting Verdict Thresholds

**Score-Based Verdicts**:
```python
VERDICT_THRESHOLDS = {
    'analysis_ready': 70,         # Score >= 70 = ready
    'not_ready': 50,              # Score < 50 = not ready
}
```

### Memory Configuration

**Storage Settings**:
```python
MEMORY_CONFIG = {
    'user_id': 'ds_agent_system',
    'max_history': 50,            # Max datasets to track
    'enable_persistence': True,
}
```

### LLM Configuration

**Model Settings**:
```python
LLM_CONFIG = {
    'model': 'llama3',
    'temperature': 0.2,           # Low for deterministic
    'top_p': 0.9,
    'max_tokens': 500,
}
```

---

## 📦 Dependencies

### Required Python Packages

```python
pandas          # Data manipulation and CSV loading
numpy           # Numerical operations
mem0            # Memory management library
ollama          # Local LLM client (for Ollama service)
qdrant-client   # Vector database (used by Mem0)
```

### External Services

1. **Ollama** (Required for LLM explanations)
   - Install: https://ollama.ai
   - Pull model: `ollama pull llama3`
   - Pull embedder: `ollama pull nomic-embed-text`
   - Service must be running on `http://localhost:11434`

2. **Qdrant** (Optional - used by Mem0)
   - Local file-based storage (no separate service needed)
   - Data stored in `qdrant_data/` directory

### Installation

```bash
# Install Python packages
pip install pandas numpy mem0 ollama qdrant-client

# Install and start Ollama
# Follow instructions at https://ollama.ai

# Pull required models
ollama pull llama3
ollama pull nomic-embed-text
```

### System Requirements

- Python 3.8+
- 4GB+ RAM (for Ollama models)
- Disk space for Qdrant vector storage (grows with analysis history)

---

## 🔍 Key Design Decisions

### Why Deterministic Scoring?

- **Reproducibility**: Same dataset always gets same score
- **Transparency**: All scoring logic is visible in code
- **No Hallucination**: LLM cannot invent metrics
- **Trust**: Users can verify calculations

### Why LLM Only for Explanation?

- **Separation of Concerns**: Computation vs. Communication
- **Reliability**: Core functionality works even if LLM fails
- **Control**: Prevents LLM from making decisions
- **Debugging**: Easier to debug deterministic code

### Why Persistent Memory?

- **Trend Detection**: Enables quality trend analysis
- **Comparison**: Compare current dataset to past
- **Learning**: System "remembers" past analyses
- **Context**: Provides historical context for explanations

### Why Local Ollama?

- **Privacy**: Data never leaves local machine
- **Cost**: No API costs
- **Control**: Full control over model and parameters
- **Offline**: Works without internet connection

---

## 🚀 Future Enhancements

Potential improvements:

1. **Pattern Detection**: Track recurring issues across multiple datasets
2. **Advanced Cleaning**: (Implemented in v0.3)
3. **Automated EDA**: (Implemented in v0.4)
2. **Export Formats**: JSON/CSV export of analysis results
3. **Custom Rules**: User-defined quality rules
4. **Visualization**: Charts and graphs for trends
5. **Integration**: API endpoints for programmatic access
6. **Multi-format Support**: Excel, Parquet, JSON input support

---

## 📝 Notes

- The system is designed to be **production-ready** with robust error handling
- All quality checks are **statistically sound** and avoid false positives
- Memory storage is **privacy-preserving** (no raw data stored)
- LLM explanations are **constrained** to prevent hallucination
- The codebase follows **clean architecture** principles with clear separation of concerns

---

## 🤝 Contributing

This is a self-contained data quality analysis system. To extend:

1. Add new quality checks in `quality_agent.py`
2. Adjust thresholds in `config.py`
3. Add new report types in `reports/`
4. Extend memory storage in `memory_manager.py`

---

## 📄 License

[Add license information if applicable]

---

**Version**: 0.2  
**Last Updated**: [Current Date]  
**Author**: AI Data Science Employee System

