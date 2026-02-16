# End-to-End ML Pipeline Guide (v0.1 → v0.8 + v2 Supervisor)

**Complete Machine Learning Pipeline from Raw Data to Production Model**

---

## 📋 Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Stage-by-Stage Execution](#stage-by-stage-execution)
- [Integrated Execution](#integrated-execution)
- [Pipeline Outputs](#pipeline-outputs)
- [Monitoring Pipeline Progress](#monitoring-pipeline-progress)
- [Troubleshooting](#troubleshooting)

---

## 🚀 v2.0 Production Architecture

**The v2.0 system (`ai_ds_v2/`) introduces a supervised, deterministic architecture for production deployments.**

### Key Components

| Component | Role | Logic |
|-----------|------|-------|
| **SupervisorRouter** | Orchestrator | Limits steps (50 max), retries failures (2^n backoff), enforces timeouts. |
| **IntentParser** | Brain | Classifies user request (AutoML vs EDA vs SQL) with confidence scores. |
| **ConfidenceValidator** | Safety | Blocks low-confidence requests (<0.75) or poor quality data. |
| **WorkflowPlanner** | Strategist | Maps intents to deterministic 5-10 step execution plans. |

### v2.0 Execution Flow

```mermaid
graph TD
    User[User Request] --> API[FastAPI /v2/execute]
    API --> Intent[Intent Parser]
    Intent --> Confidence{Confidence > 0.75?}
    Confidence -- No --> Clarification[Ask User]
    Confidence -- Yes --> Plan[Workflow Planner]
    Plan --> Supervisor[Supervisor Router]
    Supervisor --> Agent1[Agent: DataQuality]
    Supervisor --> Agent2[Agent: EDA]
    Supervisor --> Agent3[Agent: AutoML]
    Agent3 --> Result[Final Artifacts]
```

### v1 + v2 Co-existence via Pipeline Router

The `pipeline_router.py` module allows CSV uploads to execute through **either** v1 or v2:

```python
from pipeline_router import run_pipeline

# v1: Direct AutonomousExecutor (legacy)
result = run_pipeline("data.csv", "target", mode="v1")

# v2: Supervised orchestration
result = run_pipeline("data.csv", "target", mode="v2")
```

**v2 does NOT replace v1.** v2 agents call v1 modules through tool wrappers:
- `ProfilerTool` → `ds_agent_v0_1.DataProfiler`
- `EDATool` → `ds_agent_v0_4.EDAAgent`
- `AutoMLTool` → `ds_agent_v0_7.TwoStageTrainer`

### Differences from v1.0
- **Stateful**: Execution can be paused/resumed via `StateManager`.
- **Observable**: Full telemetry traces for every function call.
- **Safe**: No infinite loops (hard step limit) or hanging processes (timeouts).

---

## 🎯 Pipeline Overview

The AI Data Science Employee executes a complete machine learning workflow through **8 distinct stages**, each building upon the previous one to transform raw data into production-ready models.

### Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAW DATASET (CSV)                         │
│                     datasets/your_data.csv                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ START PIPELINE
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.1: DATA PROFILER                                             │
│  ────────────────────────────────────────────────────────────   │
│  Understands your dataset                                        │
│  • Dataset shape (rows × columns)                                │
│  • Column types (numeric, categorical, datetime)                 │
│  • Summary statistics                                            │
│  • LLM-generated professional analysis report                    │
│                                                                  │
│  Output: profiling_report.json                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.2: QUALITY GATEKEEPER                                        │
│  ────────────────────────────────────────────────────────────   │
│  Detects data quality issues deterministically                   │
│  • Missing values (50%+, 30-50%, 10-30% thresholds)              │
│  • Duplicate rows                                                │
│  • Constant columns (zero variability)                           │
│  • Mixed-type columns                                            │
│  • High cardinality categoricals                                 │
│  • Quality score (0-100) with penalty formula                    │
│                                                                  │
│  Output: quality_report.json, quality_score                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.3: AUTO REMEDIATION ENGINE                                   │
│  ────────────────────────────────────────────────────────────   │
│  Automatically fixes safe data quality issues                    │
│  • Remove duplicate rows                                         │
│  • Drop constant columns                                         │
│  • Drop high missing columns (>30%)                              │
│  • Impute moderate missing (10-30%) with median/mode             │
│  • Coerce mixed types to numeric (if >80% numeric)               │
│  • Handle outliers with IQR method                               │
│  • Normalize text (lowercase, strip whitespace)                  │
│  • Full audit trail of all changes                               │
│                                                                  │
│  Output: cleaned_data.csv, cleaning_report.json                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.4: AUTOMATED EDA AGENT                                       │
│  ────────────────────────────────────────────────────────────   │
│  Human-like exploratory data analysis                            │
│  • Univariate: distributions, outliers, normality tests          │
│  • Bivariate: correlations, ANOVA, chi-square tests              │
│  • Multivariate: PCA, K-means clustering                         │
│  • Time series analysis (if applicable)                          │
│  • LLM hypothesis generation                                     │
│  • Business context integration                                  │
│  • Guardrails validation (data leakage, bias)                    │
│                                                                  │
│  Output: eda_report.json (11-step analysis)                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.5: INSIGHTS & RECOMMENDATION AGENT                           │
│  ────────────────────────────────────────────────────────────   │
│  Hybrid rule-based + LLM-powered insight generation              │
│  • Correlation insights (high/moderate)                          │
│  • Outlier detection and flagging                                │
│  • Class imbalance detection                                     │
│  • Feature importance hints                                      │
│  • PII detection and masking                                     │
│  • Confidence scores (0.0-1.0) for each insight                  │
│  • Actionable recommendations                                    │
│                                                                  │
│  Output: insights_v05.json, recommendations                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.6: FEATURE ENGINEERING MODULE                                │
│  ────────────────────────────────────────────────────────────   │
│  Insight-driven feature creation and selection                   │
│  • Correlation-based features (interactions, ratios)             │
│  • Polynomial features (squared, cubed)                          │
│  • Binning features (age groups, income brackets)                │
│  • TF-IDF text feature extraction                                │
│  • Smart encoding:                                               │
│    - One-hot (<10 unique values)                                 │
│    - Target encoding (≥10 unique values)                         │
│  • Three-stage feature selection:                                │
│    1. Filter methods (variance, correlation)                     │
│    2. Embedded methods (tree importance, L1)                     │
│    3. Wrapper methods (RFE)                                      │
│                                                                  │
│  Output: feature_engineered_df.csv, feature_metadata.json,       │
│          preprocessor.pkl                                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.7: AUTOML CORE MODULE                                        │
│  ────────────────────────────────────────────────────────────   │
│  End-to-end automated machine learning                           │
│  • Problem detection (classification/regression)                 │
│  • Smart data splitting (stratified/temporal)                    │
│  • Meta-learning warm-start recommendations                      │
│  • Model pool: XGBoost, LightGBM, CatBoost, RF, Linear           │
│  • Two-stage training:                                           │
│    1. Baseline: all models with defaults                         │
│    2. Optuna: hyperparameter tuning for top N                    │
│  • Voting ensemble (top 3-5 models)                              │
│  • SHAP explainability                                           │
│                                                                  │
│  Output: best_model.pkl, model_metadata.json,                    │
│          shap_explanations.json                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  v0.8: RL OPTIMIZATION MODULE                                    │
│  ────────────────────────────────────────────────────────────   │
│  Self-improving AutoML with reinforcement learning               │
│  • Experience replay buffer (SARS tuples)                        │
│  • Contextual bandit model selection (UCB)                       │
│  • Q-learning preprocessing optimization                         │
│  • Transfer learning from similar datasets                       │
│  • Performance improves with more runs                           │
│                                                                  │
│  Output: rl_optimized_model.pkl, rl_metadata.json,               │
│          updated experience buffer                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   PRODUCTION-READY MODEL                         │
│  • model_bundle.pkl (preprocessor + model)                       │
│  • Complete metadata and audit trails                            │
│  • SHAP explanations                                             │
│  • Performance metrics                                           │
│  • Ready for API deployment                                      │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Stage-by-Stage Execution

You can run each stage individually for debugging or custom workflows.

### Stage 1: Data Profiling (v0.1)

```python
from ds_agent_v0_1.profiling.data_profiler import DataProfiler
import pandas as pd

# Load data
df = pd.read_csv('datasets/your_data.csv')

# Profile
profiler = DataProfiler()
profile_report = profiler.profile(df)

# Save
import json
with open('outputs/profiling_report.json', 'w') as f:
    json.dump(profile_report, f, indent=2)

print(f"Dataset: {profile_report['shape']['n_rows']} rows × {profile_report['shape']['n_cols']} columns")
print(f"Numeric columns: {len(profile_report['numeric_columns'])}")
print(f"Categorical columns: {len(profile_report['categorical_columns'])}")
```

---

### Stage 2: Quality Assessment (v0.2)

```python
from ds_agent_v0_2.quality.quality_checker import QualityChecker

# Check quality
checker = QualityChecker()
quality_report = checker.assess(df)

print(f"Quality Score: {quality_report['overall_score']}/100")
print(f"Issues Found: {len(quality_report['issues'])}")

# View issues
for issue in quality_report['issues']:
    print(f"  [{issue['severity']}] {issue['type']}: {issue['column']}")
```

---

### Stage 3: Auto Remediation (v0.3)

```python
from ds_agent_v0.3.cleaning.auto_cleaner import AutoCleaner

# Clean data
cleaner = AutoCleaner()
cleaned_df, cleaning_report = cleaner.clean(df, quality_report)

print(f"Original: {len(df)} rows → Cleaned: {len(cleaned_df)} rows")
print(f"Actions taken: {len(cleaning_report['actions'])}")

# Save cleaned data
cleaned_df.to_csv('outputs/cleaned_data.csv', index=False)
```

---

### Stage 4: EDA (v0.4)

```python
from ds_agent_v0_4.modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext

# Configure
context = AnalysisContext(
    domain="your_domain",
    project_goal="predict target_variable",
    target_variable="target"
)

config = EDAConfig(
    analysis_depth="comprehensive",
    use_llm=True,
    generate_hypotheses=True
)

# Execute EDA
controller = EDAControllerAgent(config=config)
eda_report = controller.execute(data=cleaned_df, context=context)

print(f"Insights: {len(eda_report['insights'])}")
print(f"Hypotheses: {len(eda_report['hypotheses'])}")
print(f"Warnings: {len(eda_report['guardrails']['warnings'])}")
```

---

### Stage 5: Insights Generation (v0.5)

```python
from ds_agent_v0_5.insights.insight_generator import InsightGenerator

# Generate insights
generator = InsightGenerator(use_llm=True)
insights = generator.generate(
    df=cleaned_df,
    eda_report=eda_report,
    target_column='target'
)

print(f"Total insights: {len(insights['insights'])}")
print(f"High confidence: {sum(1 for i in insights['insights'] if i['confidence'] > 0.8)}")

# Save
with open('outputs/insights_v05.json', 'w') as f:
    json.dump(insights, f, indent=2)
```

---

### Stage 6: Feature Engineering (v0.6)

```python
from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureCreator
from ds_agent_v0_6.feature_engineering.feature_selector import FeatureSelector

# Create features
creator = InsightDrivenFeatureCreator(
    target_column='target',
    text_features_config={
        'enabled': True,
        'max_features': 50
    }
)
df_features, creation_metadata = creator.create_features(
    df=cleaned_df,
    insights=insights
)

print(f"Original: {len(cleaned_df.columns)} → Created: {len(df_features.columns)}")

# Select features
selector = FeatureSelector(
    target_column='target',
    problem_type='classification'  # or 'regression'
)
df_selected, selection_metadata = selector.select_features(
    df=df_features,
    target=df_features['target']
)

print(f"Selected: {len(df_selected.columns)} features")

# Save
df_selected.to_csv('outputs/feature_engineered_data.csv', index=False)
```

---

### Stage 7: AutoML Training (v0.7)

```python
from ds_agent_v0_7.automl import (
    ProblemDetector,
    SmartDataSplitter,
    TwoStageTrainer,
    ModelEvaluator
)

# Prepare data
X = df_selected.drop('target', axis=1)
y = df_selected['target']

# Detect problem
detector = ProblemDetector()
problem_info = detector.detect(X, y)
print(f"Problem type: {problem_info['problem_type']}")

# Split data
splitter = SmartDataSplitter()
splits = splitter.split(X, y, problem_type=problem_info['problem_type'])

# Train
trainer = TwoStageTrainer(
    problem_type=problem_info['problem_type'],
    n_optuna_trials=50
)
results = trainer.train(
    X_train=splits['X_train'],
    y_train=splits['y_train'],
    X_val=splits['X_val'],
    y_val=splits['y_val']
)

print(f"Best model: {results['best_model_name']}")
print(f"Score: {results['best_score']:.4f}")

# Save
import joblib
joblib.dump(results['best_model'], 'outputs/best_model.pkl')
```

---

### Stage 8: RL Optimization (v0.8)

```python
from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML

# RL-optimized training
rl_automl = RLOptimizedAutoML()
rl_results = rl_automl.fit(X, y)

print(f"RL-recommended model: {rl_results['recommended_model']}")
print(f"Performance: {rl_results['score']:.4f}")
print(f"Improvement: {rl_results['improvement']:.2%}")

# Save RL-optimized model
joblib.dump(rl_results['model'], 'outputs/rl_optimized_model.pkl')
```

---

## 🚀 Integrated Execution

**Recommended**: Run the complete pipeline end-to-end with a single command.

### Command Line (v1 — Direct)

```bash
# Complete pipeline with all stages
python main_pipeline_integrated.py datasets/your_data.csv --target target_column

# With custom options
python main_pipeline_integrated.py datasets/your_data.csv \
    --target target_column \
    --output-dir outputs/my_run \
    --no-rl  # Disable RL optimization if needed
```

### Pipeline Router (v1 or v2)

```bash
# Via API (CSV upload)
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@dataset.csv" -F "target_column=type" -F "mode=v2"

# Via Python
from pipeline_router import run_pipeline
result = run_pipeline("dataset.csv", "type", mode="v2")
```

### Python API

```python
from main_pipeline_integrated import run_complete_pipeline
import pandas as pd

# Load data
df = pd.read_csv('datasets/your_data.csv')

# Run complete pipeline
results = run_complete_pipeline(
    df=df,
    target_column='target',
    output_dir='outputs/my_run',
    use_rl=True,
    verbose=True
)

# Access results
print(f"Pipeline completed in {results['total_time']:.2f} seconds")
print(f"Best model: {results['best_model_name']}")
print(f"Test score: {results['test_score']:.4f}")
print(f"Output directory: {results['output_dir']}")

# Artifacts created:
# - cleaned_data.csv
# - feature_engineered_data.csv
# - best_model.pkl
# - model_bundle.pkl (preprocessor + model)
# - run_metadata.json (complete pipeline metadata)
# - plots/ (visualizations)
```

---

## 📦 Pipeline Outputs

After completion, find all outputs in `outputs/run_YYYYMMDD_HHMMSS/`:

### Directory Structure

```
outputs/run_20260212_153000/
├── 📊 Data Artifacts
│   ├── cleaned_data.csv                  # v0.3 output
│   ├── feature_engineered_data.csv       # v0.6 output
│   └── test_predictions.csv              # Model predictions
│
├── 🤖 Model Artifacts
│   ├── best_model.pkl                    # Trained model only
│   ├── model_bundle.pkl                  # Preprocessor + model (production)
│   └── preprocessor.pkl                  # Feature engineering pipeline
│
├── 📄 Metadata & Reports
│   ├── run_metadata.json                 # Complete pipeline metadata
│   ├── profiling_report.json             # v0.1 output
│   ├── quality_report.json               # v0.2 output
│   ├── cleaning_report.json              # v0.3 output
│   ├── eda_report.json                   # v0.4 output
│   ├── insights_v05.json                 # v0.5 output
│   ├── feature_metadata.json             # v0.6 output
│   ├── model_metadata.json               # v0.7 output
│   └── rl_metadata.json                  # v0.8 output (if enabled)
│
└── 📈 Visualizations
    └── plots/
        ├── feature_importance.png
        ├── correlation_heatmap.png
        ├── distribution_plots.png
        └── confusion_matrix.png
```

### Key Files

#### `run_metadata.json`
Complete pipeline execution summary:
```json
{
  "run_id": "run_20260212_153000",
  "dataset": "customer_churn.csv",
  "target": "churned",
  "problem_type": "classification",
  "pipeline_stages": {
    "v0_1_profiling": {"status": "success", "time": 2.3},
    "v0_2_quality": {"status": "success", "time": 1.5},
    "v0_3_cleaning": {"status": "success", "time": 3.2},
    "v0_4_eda": {"status": "success", "time": 12.5},
    "v0_5_insights": {"status": "success", "time": 5.8},
    "v0_6_features": {"status": "success", "time": 8.2},
    "v0_7_automl": {"status": "success", "time": 156.3},
    "v0_8_rl": {"status": "success", "time": 2.1}
  },
  "total_time": 191.9,
  "best_model": "XGBoost",
  "test_score": 0.9234,
  "metrics": {
    "accuracy": 0.9234,
    "f1_score": 0.9102,
    "roc_auc": 0.9567
  }
}
```

#### `model_bundle.pkl`
Production-ready artifact (use for API serving):
```python
import joblib

# Load bundle
bundle = joblib.load('outputs/run_20260212_153000/model_bundle.pkl')

# Make predictions with RAW data
raw_input = {
    'show_id': 's100',
    'type': 'Movie',
    'release_year': 2020,
    # ... original features
}
prediction = bundle.predict(raw_input)
```

---

## 📊 Monitoring Pipeline Progress

### Real-Time Monitoring

```python
import logging

# Enable verbose logging
logging.basicConfig(level=logging.INFO)

# Run with progress updates
results = run_complete_pipeline(
    df=df,
    target_column='target',
    verbose=True  # Shows stage-by-stage progress
)
```

**Console Output**:
```
[INFO] Starting complete ML pipeline...
[INFO] Stage 1/8: Data Profiling... ✓ (2.3s)
[INFO] Stage 2/8: Quality Assessment... ✓ (1.5s)
[INFO] Stage 3/8: Auto Remediation... ✓ (3.2s)
[INFO] Stage 4/8: EDA Analysis... ✓ (12.5s)
[INFO] Stage 5/8: Insight Generation... ✓ (5.8s)
[INFO] Stage 6/8: Feature Engineering... ✓ (8.2s)
[INFO] Stage 7/8: AutoML Training... ✓ (156.3s)
[INFO] Stage 8/8: RL Optimization... ✓ (2.1s)
[INFO] Pipeline completed in 191.9 seconds
[INFO] Best model: XGBoost (test score: 0.9234)
```

### Dashboard Monitoring

**Streamlit** (legacy):
```bash
streamlit run dashboard/app.py
# → http://localhost:8501 — includes v1/v2 mode selector
```

**React Dashboard** (premium):
```bash
cd dashboard-ui && npm run dev
# → http://localhost:5173 — glassmorphism UI with agent timeline
```

Both dashboards connect to the same FastAPI backend on port 8000.

---

## 🛠 Troubleshooting

### Common Issues

#### Issue 1: Pipeline fails at v0.3 cleaning

**Symptom**: `AutoCleaner` raises exception

**Solution**:
```python
# Run v0.2 to check quality score
quality_report = checker.assess(df)
if quality_report['overall_score'] < 50:
    print("Data quality too poor for auto-cleaning")
    # Manual intervention needed
```

#### Issue 2: Optuna tuning takes too long

**Symptom**: v0.7 stage running for hours

**Solution**:
```python
# Reduce Optuna trials
trainer = TwoStageTrainer(
    n_optuna_trials=20,  # Instead of 50
    optuna_timeout=1800  # 30 min timeout
)
```

#### Issue 3: Out of memory during feature engineering

**Symptom**: `MemoryError` at v0.6

**Solution**:
```python
# Reduce TF-IDF features
creator = InsightDrivenFeatureCreator(
    text_features_config={
        'enabled': True,
        'max_features': 20  # Reduce from 50
    }
)
```

#### Issue 4: RL not improving performance

**Symptom**: v0.8 shows 0% improvement

**Solution**:
```bash
# This is expected on first run (cold start)
# RL improves after 10-20 runs with similar datasets
# For immediate results, disable RL:
python main_pipeline_integrated.py data.csv --target col --no-rl
```

---

## 🎯 Best Practices

### 1. Start with Integrated Pipeline

Always start with `main_pipeline_integrated.py` unless you have a specific reason to run stages individually.

### 2. Review Quality Score

Check v0.2 quality score before proceeding:
- **80-100**: Excellent, proceed normally
- **60-79**: Good, auto-cleaning will help
- **40-59**: Poor, may need manual intervention
- **<40**: Critical, manual data preparation required

### 3. Monitor v0.7 Training

This is the longest stage. Monitor progress and adjust:
- **Small datasets** (\u003c10K rows): Use 50-100 Optuna trials
- **Medium datasets** (10K-100K): Use 30-50 trials
- **Large datasets** (\u003e100K): Use 20-30 trials

### 4. Use RL for Production

Enable RL optimization (v0.8) for production pipelines that run regularly on similar data.

### 5. Validate Outputs

Always check `run_metadata.json` for:
- Stage completion status
- Error messages
- Performance metrics
- Timing information

---

## 📚 Additional Resources

- **[HOW_TO_RUN.md](./HOW_TO_RUN.md)**: Complete setup and execution guide
- **[README.md](./README.md)**: Main project documentation
- **[dashboard-ui/README.md](./dashboard-ui/README.md)**: React dashboard documentation
- **Individual Stage READMEs**: Detailed documentation for each version

---

**Pipeline Status**: Production-Ready ✅  
**Last Updated**: February 17, 2026

This end-to-end pipeline has been battle-tested on multiple datasets and supports both v1 (legacy) and v2 (supervised) execution modes.
