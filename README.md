# AI Data Science Employee (AI DS Agent)

**Production-Grade End-to-End AutoML Platform with LLM Intelligence**

[![Version](https://img.shields.io/badge/version-2.0-blue.svg)](https://github.com/sudhanva777/AI-Data-Science-Employee)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)]()
[![Pipeline](https://img.shields.io/badge/pipeline-v0.1→v0.8-purple.svg)]()
[![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Llama3-red.svg)](https://ollama.ai)
[![AutoML](https://img.shields.io/badge/AutoML-Optuna%20%7C%20XGBoost%20%7C%20LightGBM-yellow.svg)]()
[![RL](https://img.shields.io/badge/RL-Q--Learning%20%7C%20Bandits-cyan.svg)]()
[![API](https://img.shields.io/badge/API-FastAPI-teal.svg)]()
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)]()

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [🚀 **v2.0 Production System**](#-v20-production-system)
- [🆕 What's New in v1.0](#-whats-new-in-v10)
- [Architecture Evolution](#architecture-evolution)
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Production Deployment](#production-deployment)
- [API Reference](#api-reference)
- [Technical Stack](#technical-stack)
- [Contributing](#contributing)

---

## 🎯 Project Overview

**AI Data Science Employee** is a production-grade, end-to-end AutoML platform that automates the complete machine learning workflow from data quality validation to model deployment. The system simulates a real-world data science team by:

- **Profiling** datasets with professional analysis reports (v0.1)
- **Detecting** data quality issues deterministically (v0.2)
- **Automatically remediating** safe issues with full audit trails (v0.3)
- **Analyzing** data comprehensively with statistical rigor (v0.4)
- **Generating** LLM-powered insights and hypotheses (v0.5)
- **Engineering** features driven by insights (v0.6)
- **Training** models with Optuna hyperparameter tuning (v0.7)
- **Optimizing** with reinforcement learning (v0.8)
- **Serving** predictions via REST API with bundled preprocessing
- **Visualizing** results through interactive dashboard

The system follows enterprise-grade design principles: deterministic logic, modular architecture, conservative cleaning strategies, complete traceability, and production-ready inference.

---

## 🚀 v2.0 Production System

**Enterprise-Grade Autonomous Data Science Platform**

The `ai_ds_v2/` package introduces a completely re-architected production system built for safety, determinism, and observability.

### Key Features
- **🛡️ Safety Guards**: Thread-based timeouts, execution step limits (50), and confidence validation.
- **👁️ Observability**: Full telemetry tracking (success/failure, time, memory) and structured audit logs.
- **⚡ Performance**: Optimized execution with exponential retry backoff and state checkpointing.
- **🔧 Deterministic**: Rule-based workflow planning for predictable outcomes.

### Architecture
- **Orchestration**: `SupervisorRouter` manages agent execution with strict safety boundaries.
- **Infrastructure**: Pydantic-typed schemas (`ai_ds_v2/schemas/`) and strict config management (`config.py`).
- **Agents**: Specialized agents (`DataQuality`, `EDA`, `AutoML`, `SQL`) wrapping proven v1.0 logic.

---

## 🆕 What's New in v1.0

### Production Inference Pipeline ⭐ **NEW**

**Problem Solved**: Training and inference preprocessing mismatch causes prediction failures in production.

**Solution**: Bundled preprocessing + model artifact ensures identical transformations.

```python
# Training automatically saves bundle
model_bundle.pkl  # Contains: preprocessor + model + schema

# Inference uses bundle (preprocessing applied automatically)
POST /predict
{
  "features": {"type": "Movie", "release_year": 2020, ...}  # RAW input
}
```

**Key Features**:
- ✅ **Same preprocessing** - Bundle applies identical transformations as training
- ✅ **Raw inputs only** - Users provide original data, not engineered features
- ✅ **Backward compatible** - Legacy runs without bundle still work
- ✅ **Schema validation** - Input validation against training schema

**Files**:
- `inference_bundle.py` - InferenceBundle class for bundled artifacts
- `model_bundle.pkl` - Saved bundle (preprocessor + model) in each run

---

### FastAPI Production Server ⭐ **NEW**

**RESTful API** for model serving with automatic preprocessing:

```bash
# Start API server
python api_server.py

# Health check
GET /health

# Single prediction (raw input)
POST /predict
{
  "features": {
    "show_id": "s100",
    "type": "Movie",
    "release_year": 2020,
    "rating": "PG-13",
    ...
  }
}

# Batch prediction
POST /predict/batch
{
  "instances": [
    {"type": "Movie", "release_year": 2020, ...},
    {"type": "TV Show", "release_year": 2021, ...}
  ]
}

# List available models
GET /models
```

**Features**:
- Production-grade error handling
- Automatic bundle loading
- Input validation
- Probability outputs for classification
- Backward compatibility with legacy models

---

### Streamlit Interactive Dashboard ⭐ **NEW**

**Web UI** for pipeline interaction and visualization:

```bash
# Start dashboard
streamlit run dashboard/app.py
```

**Pages**:

1. **🚀 Run Pipeline**
   - Upload CSV datasets
   - Select target column
   - **v1/v2 mode selector** — choose Legacy or Supervised execution
   - Monitor training progress

2. **📊 View Results**
   - Browse all training runs
   - View metrics and timing
   - Explore generated plots
   - Inspect run metadata

3. **🎯 Inference**
   - Make predictions with raw inputs
   - View expected schema
   - Get probability distributions
   - Validate input automatically

---

### DataMind UI — React Control Panel ⭐ **NEW**

**Event-driven, cloud-native AI control panel** built with React + Vite + TypeScript:

```bash
cd datamind-ui
npm install
npm run dev
# → http://localhost:5173
```

**Architecture**:
- **Event Bus + Stream Manager**: Real-time SSE for pipeline progress & AI assistant
- **React Query (TanStack v5)**: Automatic data fetching, caching & refetching
- **Zustand Stores**: Global state for pipelines, datasets, models, monitoring
- **Action Dispatchers**: Centralized side-effect management

**Pages**:
- **Dashboard**: Overview metrics, health status, recent activity
- **Pipeline**: Real-time stage visualization with progress streaming
- **Datasets**: Upload, browse, and inspect dataset schemas
- **Models**: Model registry with metrics, deploy/archive actions
- **Monitoring**: Drift alerts, latency tracking, prediction rate
- **SQL Analyst**: Run queries with AI-generated insights
- **AI Assistant**: Streaming chat with multi-agent routing

**Tech**: React 19, Vite 7, TypeScript 5.9, Tailwind CSS v4, Zustand, React Query, Recharts, Lucide React

---

### Infrastructure Components ⭐ **NEW**

**MLflow Integration**:
```python
# Automatic experiment tracking
from infrastructure.mlflow_integration import AutoMLTracker

tracker = AutoMLTracker()
tracker.log_best_model(model, metrics)
```

**Qdrant Vector Storage**:
```python
# Store run history for meta-learning
from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager

qdrant = EnhancedQdrantManager()
qdrant.store_run(run_id, model_name, score)
```

**Visualization Generator**:
```bash
# Generate presentation-ready plots
python generate_plots.py --run outputs/run_20260208_103215
```

Generates:
- Feature importance charts
- Correlation heatmaps
- Distribution plots
- Model performance metrics

---

### TF-IDF Text Feature Extraction ⭐ **NEW**

**Automatic text feature extraction** integrated into v0.6 Feature Engineering:

```python
# Automatically detects text columns and extracts TF-IDF features
# Configurable:
# - max_features: Top N features to keep
# - min_df: Minimum document frequency
# - max_df: Maximum document frequency
```

**Metadata tracking**:
```json
{
  "text_features": {
    "enabled": true,
    "columns_processed": ["description", "title"],
    "total_features": 50,
    "vectorizer_params": {...}
  }
}
```

---

## 🏗️ Architecture Evolution

The project has evolved through **eight major versions**, each building upon the previous:

### [v0.1 — Data Profiler](./ds_agent_v0_1/README.md)

**Purpose**: Professional dataset understanding and description

**Capabilities**:
- Dataset shape and schema analysis
- Summary statistics generation
- Professional analysis reports using local LLM (Ollama/Llama3)

---

### [v0.2 — Quality Gatekeeper](./ds_agent_v0_2/README.md)

**Purpose**: Deterministic data quality detection and scoring

**Capabilities**:
- Missing value detection (50%+, 30-50%, 10-30% thresholds)
- Duplicate detection
- Constant column detection
- Mixed-type detection
- Cardinality analysis
- Deterministic quality scoring (0-100)
- Persistent memory using Mem0 + Qdrant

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

**Core Cleaning Operations**:

| Issue Type | Trigger | Action | Safety |
|------------|---------|--------|--------|
| **Duplicate Rows** | `DUPLICATE_ROWS` | `df.drop_duplicates()` | ✅ Safe |
| **Constant Columns** | `CONSTANT` | Drop column | ✅ Safe |
| **High Missing (>30%)** | `MISSING_HIGH` + severity HIGH/CRITICAL | Drop column | ✅ Safe |
| **Moderate Missing (10-30%)** | `MISSING_MODERATE` | Impute (median/mode) | ✅ Safe |
| **Mixed Types** | `MIXED_TYPES` | Coerce to numeric if >80% numeric | ⚠️ Creates NaN |
| **Identifiers** | `LIKELY_IDENTIFIER` | Exclude from analysis | ✅ Safe |

**Advanced Rules**:
- IQR outlier handling
- Text normalization
- Invalid numeric range fixes

---

### [v0.4 — Automated EDA Agent](./ds_agent_v0_4/modules/v0_4_eda_agent/README.md)

**Purpose**: Human-like exploratory data analysis with LLM-powered insights

**Capabilities**:
- **Univariate Analysis**: Distributions, outliers, skewness, normality tests
- **Bivariate Analysis**: Correlations, ANOVA, chi-square tests
- **Multivariate Analysis**: PCA, K-means clustering
- **AI-Powered Intelligence**: Hypothesis generation, insight narration

**11-Step Pipeline**:
1. Context processing
2. Profiling summary (v0.1-v0.3 integration)
3. Univariate analysis
4. Bivariate analysis
5. Multivariate analysis
6. Specialized analysis (time series)
7. Hypothesis generation (LLM)
8. Insight narration (LLM)
9. Insight prioritization
10. Guardrails validation
11. Report compilation

---

### [v0.5 — Insights & Recommendation Agent](./ds_agent_v0_5/README.md)

**Purpose**: Hybrid rule-based + LLM-powered insight generation

**Capabilities**:
- **Rule Engine**: Deterministic detection of correlations, outliers
- **LLM Reasoning**: Natural language synthesis (Ollama)
- **Confidence Scoring**: 0.0 - 1.0 score for every insight
- **PII Detection**: Automatically masks sensitive data

**Output Format**:
```json
{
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

### [v0.6 — Feature Engineering Module](./ds_agent_v0_6/)

**Purpose**: Insight-driven feature creation and intelligent feature selection

**Capabilities**:
- **Automatic Feature Creation**: Generates features from v0.5 insights
- **Domain-Aware Transformations**: Smart encoding based on characteristics
- **TF-IDF Text Features**: Automatic text feature extraction ⭐ **NEW**
- **Three-Stage Selection**: Filter → Embedded → Wrapper

**Technology**:
- scikit-learn TfidfVectorizer for text features
- Smart categorical encoding (one-hot vs target encoding)
- Polynomial features for key variables

---

### [v0.7 — AutoML Core Module](./ds_agent_v0_7/)

**Purpose**: End-to-end automated machine learning

**Capabilities**:
- **Problem Detection**: Auto-detect classification, regression, time-series
- **Meta-Learning**: Warm-start recommendations based on dataset characteristics
- **Two-Stage Training**: Baseline models + Optuna hyperparameter tuning
- **Voting Ensemble**: Automatic ensemble of top-performing models
- **SHAP Integration**: Feature importance and model explanations

**Architecture**:
```
AutoML Pipeline
├── ProblemDetector      - Classification/Regression detection
├── SmartDataSplitter    - Stratified/Temporal splitting
├── MetaLearner          - Warm-start recommendations
├── ModelPoolManager     - XGBoost, LightGBM, CatBoost, RF
├── TwoStageTrainer      - Baseline + Optuna tuning
├── ModelEvaluator       - Performance metrics & ensemble
└── ExplainabilityEngine - SHAP & feature importance
```

---

### [v0.8 — RL Optimization Module](./ds_agent_v0_8/)

**Purpose**: Self-improving AutoML with reinforcement learning

**Capabilities**:
- **Experience Replay Buffer**: SARS storage for learning from experiments
- **Contextual Bandits**: Explore-exploit model selection
- **Q-Learning Agent**: Learns optimal preprocessing sequences
- **Transfer Learning**: Knowledge transfer between similar datasets

**Architecture**:
```
RL-Optimized AutoML
├── ExperienceReplayBuffer - Stores SARS tuples
├── ContextualBanditAgent  - Model selection with UCB
├── QLearningAgent         - Sequential decision optimization
└── RLOptimizedAutoML      - Full pipeline orchestration
```

---

### [v2.3 — Autonomous Supervisor](./autonomous_executor.py) ⭐ **NEW**

**Purpose**: Production-grade agentic supervisor with Safety Contract enforcement

**Key Features**:
- **State Persistence**: Resume workflows after interruptions
- **Dynamic Decision Engine**: Intelligent agent selection  
- **Stage Readiness Logic**: Skip unnecessary steps
- **Safety Contract**: Validates all outputs (8 rules)
- **Fault Tolerance**: Automatic retries with safe fallbacks

**Usage**:
```bash
python autonomous_executor.py data.csv --target price
```

See [`CHANGELOG.md`](./CHANGELOG.md) for upgrade details.

---

## ✨ Key Features

### End-to-End Automation
- Complete pipeline from raw data to deployed model
- Automatic data quality assessment and cleaning
- LLM-powered insights and feature engineering
- Hyperparameter optimization with Optuna
- RL-based model selection

### Production-Ready Inference
- **Bundled Preprocessing**: Preprocessor + model in single artifact
- **Raw Input API**: Accepts original data, applies transformations automatically
- **Schema Validation**: Input validation against training schema
- **Backward Compatible**: Works with legacy models

### Interactive Dashboard
- Web-based UI for pipeline interaction
- Real-time training monitoring
- Result visualization and exploration
- Inference testing with schema guidance

### Enterprise Features
- **MLflow Integration**: Automatic experiment tracking
- **Qdrant Storage**: Vector database for meta-learning
- **Docker Support**: Containerized deployment
- **Comprehensive Logging**: Full audit trail

### Advanced ML Capabilities
- **TF-IDF Text Features**: Automatic text feature extraction
- **SHAP Explainability**: Model interpretation
- **Ensemble Methods**: Voting ensembles of top models
- **RL Optimization**: Self-improving model selection

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Ollama installed and running
- Required Python packages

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
pip install -r requirements.txt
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

### Usage

#### 🎯 Complete Integrated Pipeline (Recommended)

**End-to-end training** with all features:

```bash
python main_pipeline_integrated.py datasets/netflix_titles.csv --target type
```

This automatically:
- ✅ Runs v0.1-v0.5 (profiling, quality, cleaning, EDA, insights)
- ✅ Performs v0.6 feature engineering (including TF-IDF)
- ✅ Trains models with v0.7 AutoML
- ✅ Optimizes with v0.8 RL
- ✅ Saves **model_bundle.pkl** for production inference
- ✅ Generates comprehensive reports

**Options**:
```bash
# Disable RL optimization
python main_pipeline_integrated.py data.csv --target col --no-rl

# Use existing v0.5 insights
python main_pipeline_integrated.py data.csv --target col --use-existing-v05
```

---

#### 🌐 Start API Server

**Production inference server**:

```bash
python api_server.py
```

API runs on `http://localhost:8000`

**Endpoints**:
- `GET /health` - Health check
- `POST /predict` - Single prediction (raw input)
- `POST /predict/batch` - Batch predictions
- `POST /run-pipeline` - CSV upload + pipeline execution (v1 or v2) ⭐ **NEW**
- `GET /models` - List available models

**Run Pipeline** (v1/v2 co-existence):
```bash
# v1 mode — legacy AutonomousExecutor
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@dataset.csv" -F "target_column=price" -F "mode=v1"

# v2 mode — supervised orchestration
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@dataset.csv" -F "target_column=price" -F "mode=v2"
```

**Prediction Example**:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "show_id": "s100",
      "type": "Movie",
      "title": "Example Movie",
      "release_year": 2020,
      "rating": "PG-13",
      "duration": "90 min"
    }
  }'
```

---

#### 📊 Start Dashboards

**Option A: Streamlit Dashboard** (legacy):

```bash
streamlit run dashboard/app.py
# → http://localhost:8501
```

**Option B: DataMind UI** (recommended — full-featured React control panel):

```bash
cd datamind-ui
npm install    # first time only
npm run dev
# → http://localhost:5173
```

**Requires**: Node.js 18+, FastAPI backend running on port 8000.

**Features**:
- Real-time pipeline progress via Server-Sent Events
- Dataset management with schema inspection
- Model registry with one-click deploy
- Monitoring dashboard with drift alerts
- SQL analyst with AI-powered insights
- Streaming AI assistant chat

---

#### 📈 Generate Visualizations

**Create presentation-ready plots**:

```bash
# For latest run
python generate_plots.py

# For specific run
python generate_plots.py --run outputs/run_20260208_103215
```

Generates:
- Feature importance charts
- Correlation heatmaps
- Distribution plots
- Model performance metrics

---

## 🐳 Production Deployment

### Docker Deployment

**Build and run**:

```bash
# Build image
docker build -t ai-ds-employee .

# Run container
docker run -p 8000:8000 -p 8501:8501 ai-ds-employee
```

**Docker Compose** (recommended):

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

Services:
- API Server: `http://localhost:8000`
- Dashboard: `http://localhost:8501`
- MLflow UI: `http://localhost:5000`

---

## 📡 API Reference

### Health Check

```http
GET /health
```

**Response**:
```json
{
  "status": "healthy",
  "components": {
    "model_loaded": true,
    "qdrant": true,
    "mlflow": true
  }
}
```

---

### Single Prediction

```http
POST /predict
```

**Request** (raw input):
```json
{
  "features": {
    "show_id": "s100",
    "type": "Movie",
    "release_year": 2020,
    "rating": "PG-13",
    "duration": "90 min",
    "listed_in": "Drama, Thriller",
    "description": "A gripping story...",
    "country": "United States",
    "date_added": "January 1, 2020",
    "director": "John Doe",
    "cast": "Actor A, Actor B"
  }
}
```

**Response**:
```json
{
  "prediction": "Movie",
  "probability": [0.15, 0.85],
  "model_name": "LogisticRegression",
  "timestamp": "2026-02-08T10:30:00"
}
```

---

### Batch Prediction

```http
POST /predict/batch
```

**Request**:
```json
{
  "instances": [
    {"type": "Movie", "release_year": 2020, ...},
    {"type": "TV Show", "release_year": 2021, ...}
  ]
}
```

**Response**:
```json
{
  "predictions": ["Movie", "TV Show"],
  "probabilities": [[0.15, 0.85], [0.92, 0.08]],
  "model_name": "LogisticRegression",
  "count": 2,
  "timestamp": "2026-02-08T10:30:00"
}
```

---

## 🛠 Technical Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **SciPy**: Statistical computations
- **scikit-learn**: ML algorithms, feature engineering

### ML/AI Components
- **Ollama**: Local LLM inference
  - llama3:8b for insights and hypotheses
  - nomic-embed-text for embeddings
- **Optuna**: Hyperparameter optimization
- **XGBoost, LightGBM, CatBoost**: Gradient boosting models
- **SHAP**: Model explainability

### Production Infrastructure
- **FastAPI**: REST API server
- **Streamlit**: Interactive dashboard
- **MLflow**: Experiment tracking
- **Qdrant**: Vector database for meta-learning
- **Docker**: Containerization

### Storage & Memory
- **Mem0**: Memory management
- **Qdrant**: Local file-based vector database
- **JSON**: Structured report storage
- **Joblib**: Model serialization

---

## 📁 Project Structure

### Active Production Components

```
DS_agent/
│
├── 🚀 Core Execution Files
│   ├── main_pipeline_integrated.py    # PRIMARY: Complete end-to-end pipeline
│   ├── pipeline_router.py             # v1/v2 mode routing layer ⭐ NEW
│   ├── api_server.py                  # FastAPI production server
│   ├── inference_bundle.py            # Bundled preprocessing + model
│   └── generate_plots.py              # Visualization generator
│
├── 📱 Dashboards
│   ├── dashboard/
│   │   └── app.py                     # Streamlit interactive UI
│   ├── datamind-ui/                   # React AI Control Panel ⭐ NEW
│   │   ├── src/api/                   # API clients & adapters
│   │   ├── src/system/                # EventBus, StreamManager, Actions
│   │   ├── src/stores/                # Zustand global state
│   │   ├── src/pages/                 # 7 application pages
│   │   └── src/components/            # UI components
│   └── api/routers/                   # FastAPI backend routers ⭐ NEW
│       ├── datasets.py                # /api/v1/datasets
│       ├── models.py                  # /api/v1/models
│       ├── monitoring.py              # /api/v1/monitoring
│       └── pipelines.py               # /api/v1/pipelines
│
├── 🏗️ Infrastructure (REQUIRED)
│   └── infrastructure/
│       ├── enhanced_qdrant_manager.py # Vector storage
│       └── mlflow_integration.py      # Experiment tracking
│
├── ⚙️ Active ML Modules (v0.6, v0.7, v0.8)
│   ├── ds_agent_v0_6/                 # ✅ Feature Engineering
│   │   └── feature_engineering/
│   │       ├── insight_driven_creator.py  # Feature creation + TF-IDF
│   │       └── feature_selector.py        # Three-stage selection
│   │
│   ├── ds_agent_v0_7/                 # ✅ AutoML Core
│   │   └── automl/
│   │       ├── problem_detector.py
│   │       ├── data_splitter.py
│   │       ├── meta_learner.py
│   │       ├── model_pool.py
│   │       ├── trainer.py
│   │       ├── evaluator.py
│   │       └── explainability.py
│   │
│   └── ds_agent_v0_8/                 # ✅ RL Optimization
│       └── rl/
│           ├── experience_buffer.py
│           ├── contextual_bandit.py
│           ├── q_learning_agent.py
│           └── rl_automl.py
│
├── 📊 Outputs & Data
│   ├── outputs/                       # Training run outputs
│   │   └── run_YYYYMMDD_HHMMSS/
│   │       ├── model_bundle.pkl       # 📦 Production artifact
│   │       ├── best_model.pkl         # Legacy model
│   │       ├── run_metadata.json      # Complete metadata
│   │       └── plots/                 # Generated visualizations
│   │
│   └── datasets/                      # Sample datasets
│
├── 🧪 Tests
│   └── tests/
│       ├── test_v0_6_unit.py
│       ├── test_v0_7_unit.py
│       └── test_v0_8_unit.py
│
├── 🔧 Utilities
│   ├── shared/                        # Shared utilities
│   │   └── mem0_config.py
│   └── utils/                         # Helper functions
│       ├── run_manager.py             # 🏃 Run isolation & path resolution
│       └── context_manager.py         # 🧠 Global thread-safe pipeline context
│
├── 🐳 Deployment
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── requirements.txt
│
└── 📚 Documentation
    ├── README.md                      # This file
    └── RELEASE_v1.0.md               # Release notes
```

---

### Historical Components (Not in Active Execution Path)

> **Note**: These versions (v0.1 - v0.5) are preserved for historical reference and educational purposes. They are **not imported** by the main production pipeline (`main_pipeline_integrated.py`).

```
DS_agent/
│
├── 📦 Archived Versions (Educational Reference)
│   ├── ds_agent_v0_1/                 # Data Profiler
│   ├── ds_agent_v0_2/                 # Quality Gatekeeper
│   ├── ds_agent_v0.3/                 # Auto Remediation
│   ├── ds_agent_v0_4/                 # Automated EDA
│   └── ds_agent_v0_5/                 # Insights & Recommendations
│
└── 🔄 Alternative Runners (Optional)
    ├── pipeline_runner.py             # v0.1→v0.4 unified pipeline
    ├── main_automl_pipeline.py        # Standalone AutoML
    └── autonomous_executor.py         # Autonomous execution (used by pipeline_router v1 mode)
```

**Active Execution Path**:
```
main_pipeline_integrated.py
├── ds_agent_v0_6/ ✅
├── ds_agent_v0_7/ ✅
├── ds_agent_v0_8/ ✅ (when --use-rl)
├── infrastructure/ ✅
└── inference_bundle.py ✅

api_server.py + dashboard/app.py ✅
api_server.py + datamind-ui/ ✅ (React UI + /api/v1 routers)
```

---

## 🤝 Contributing

Contributions should:

1. **Maintain Determinism**: All quality checks must be deterministic
2. **Follow Design Principles**: Adhere to core principles
3. **Add Tests**: New features should include test cases
4. **Update Documentation**: Keep README up to date
5. **Preserve Backward Compatibility**: Don't break existing functionality

---

## 📄 License

MIT License - See LICENSE file for details

---

## 📞 Support

For issues, questions, or contributions, please [open an issue](https://github.com/sudhanva777/AI-Data-Science-Employee/issues).

---

**Version**: 2.2  
**Last Updated**: February 17, 2026  
**Status**: ✅ Production-Ready (v1+v2 Co-existence + DataMind UI + AutoML + Backend API)

---

*This project demonstrates production-grade ML platform engineering, including end-to-end automation, LLM integration, reinforcement learning, and production deployment. It reflects strong skills in data engineering, system design, ML operations, and applied AI architecture.*

