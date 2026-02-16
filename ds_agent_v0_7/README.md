# DS Agent v0.7 — AutoML Core Module

[![Version](https://img.shields.io/badge/version-0.7-blue.svg)](https://github.com/sudhanva777/AI-Data-Science-Employee)
[![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Model Pool](#model-pool)
- [Configuration](#configuration)
- [Integration](#integration)
- [Examples](#examples)

---

## 🎯 Overview

**DS Agent v0.7** is the **AutoML Core Module** that provides end-to-end automated machine learning capabilities. It intelligently selects, trains, and optimizes machine learning models with minimal human intervention.

### Purpose

Automate the complete machine learning workflow from problem detection to model deployment with production-ready performance.

### Key Capabilities

- **Automatic Problem Detection**: Classifies ML task type (classification, regression, time-series)
- **Smart Data Splitting**: Stratified and temporal data partitioning
- **Meta-Learning**: Warm-start model recommendations based on dataset characteristics
- **Two-Stage Training**: Fast baseline models + Optuna hyperparameter optimization
- **Model Ensembling**: Automatic voting ensemble of top performers
- **Explainability**: SHAP integration for model interpretation

---

## 🏗️ Architecture

### AutoML Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                  Input: Engineered Features                  │
│                  (from v0.6)                                 │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: Problem Detection                                  │
│  ┌─────────────────────────────────────────┐                │
│  │ • Classification vs Regression          │                │
│  │ • Binary vs Multi-class                 │                │
│  │ • Time-series detection                 │                │
│  │ • Class imbalance analysis              │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2: Smart Data Splitting                               │
│  ┌─────────────────────────────────────────┐                │
│  │ • Stratified split (classification)     │                │
│  │ • Temporal split (time-series)          │                │
│  │ • Random split (regression)             │                │
│  │ • Train/validation/test partitions      │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3: Meta-Learning                                      │
│  ┌─────────────────────────────────────────┐                │
│  │ • Dataset fingerprinting                │                │
│  │ • Historical performance lookup         │                │
│  │ • Model warm-start recommendations      │                │
│  │ • Transfer learning from similar data   │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4: Model Pool Selection                               │
│  ┌─────────────────────────────────────────┐                │
│  │ • XGBoost                               │                │
│  │ • LightGBM                              │                │
│  │ • CatBoost                              │                │
│  │ • Random Forest                         │                │
│  │ • Logistic Regression / Linear Reg      │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 5: Two-Stage Training                                 │
│  ┌─────────────────────────────────────────┐                │
│  │ Phase 1: Baseline Training              │                │
│  │  - Default hyperparameters              │                │
│  │  - Fast execution                       │                │
│  │  - All models in pool                   │                │
│  │                                         │                │
│  │ Phase 2: Optuna Optimization            │                │
│  │  - Top N baseline performers            │                │
│  │  - Bayesian hyperparameter tuning       │                │
│  │  - 50-100 trials per model              │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 6: Model Evaluation & Ensemble                        │
│  ┌─────────────────────────────────────────┐                │
│  │ • Cross-validation                      │                │
│  │ • Performance metrics                   │                │
│  │ • Voting ensemble (top 3-5 models)      │                │
│  │ • Best single model selection           │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 7: Explainability                                     │
│  ┌─────────────────────────────────────────┐                │
│  │ • SHAP feature importance               │                │
│  │ • Global explanations                   │                │
│  │ • Feature contribution analysis         │                │
│  │ • Model interpretation reports          │                │
│  └─────────────────────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Output: Trained Models + Metadata                           │
│  • best_model.pkl                                            │
│  • model_metadata.json                                       │
│  • shap_explanations.json                                    │
│  • training_history.json                                     │
└─────────────────────────────────────────────────────────────┘
```

### Core Components

#### 1. **ProblemDetector** (`problem_detector.py`)
Automatically identifies the machine learning task type.

**Capabilities**:
- Classification vs Regression detection
- Binary vs Multi-class identification
- Time-series pattern detection
- Class imbalance analysis

#### 2. **SmartDataSplitter** (`data_splitter.py`)
Intelligent data partitioning based on problem type.

**Splitting Strategies**:
- **Classification**: Stratified split to maintain class distribution
- **Time-series**: Temporal split to avoid data leakage
- **Regression**: Random split with optional stratification

#### 3. **MetaLearner** (`meta_learner.py`)
Provides warm-start recommendations using historical performance.

**Features**:
- Dataset fingerprinting (shape, types, statistics)
- Historical run lookup from Qdrant vector DB
- Model performance predictions
- Transfer learning recommendations

#### 4. **ModelPoolManager** (`model_pool.py`)
Manages curated collection of production-grade ML algorithms.

**Model Pool**:
- **Gradient Boosting**: XGBoost, LightGBM, CatBoost
- **Tree-Based**: Random Forest
- **Linear**: Logistic Regression, Linear Regression

#### 5. **TwoStageTrainer** (`trainer.py`)
Executes baseline training followed by hyperparameter optimization.

**Training Pipeline**:
1. **Baseline Phase**: All models with default parameters
2. **Optimization Phase**: Top N models with Optuna tuning

#### 6. **ModelEvaluator** (`evaluator.py`)
Evaluates model performance and creates ensembles.

**Evaluation**:
- Cross-validation
- Multiple metrics (accuracy, F1, ROC-AUC, RMSE, MAE, R²)
- Voting ensemble creation
- Best model selection

#### 7. **ExplainabilityEngine** (`explainability.py`)
Generates model interpretations using SHAP.

**Outputs**:
- Feature importance rankings
- Global SHAP explanations
- Per-feature contribution analysis

---

## ✨ Features

### 1. Automatic Problem Detection

```python
from ds_agent_v0_7.automl.problem_detector import ProblemDetector

detector = ProblemDetector()
problem_info = detector.detect(X=X_train, y=y_train)

print(f"Problem Type: {problem_info['problem_type']}")
print(f"Task: {problem_info['task']}")
print(f"Classes: {problem_info['n_classes']}")
```

**Output**:
```json
{
  "problem_type": "classification",
  "task": "binary",
  "n_classes": 2,
  "class_imbalance": false,
  "is_time_series": false
}
```

### 2. Smart Data Splitting

```python
from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter

splitter = SmartDataSplitter()
splits = splitter.split(
    X=X, 
    y=y, 
    problem_type='classification',
    stratify=True
)

X_train, X_val, X_test = splits['X_train'], splits['X_val'], splits['X_test']
y_train, y_val, y_test = splits['y_train'], splits['y_val'], splits['y_test']
```

### 3. Meta-Learning Recommendations

```python
from ds_agent_v0_7.automl.meta_learner import MetaLearner

meta_learner = MetaLearner()
recommendations = meta_learner.recommend_models(
    X=X_train,
    y=y_train,
    problem_type='classification'
)

print(f"Recommended models: {recommendations['top_models']}")
```

**Output**:
```json
{
  "top_models": ["XGBoost", "LightGBM", "RandomForest"],
  "confidence": 0.85,
  "reasoning": "Similar datasets performed best with gradient boosting"
}
```

### 4. Two-Stage Training

```python
from ds_agent_v0_7.automl.trainer import TwoStageTrainer

trainer = TwoStageTrainer(
    problem_type='classification',
    n_optuna_trials=50
)

results = trainer.train(
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val
)

print(f"Best model: {results['best_model_name']}")
print(f"Best score: {results['best_score']}")
```

### 5. Ensemble Creation

```python
from ds_agent_v0_7.automl.evaluator import VotingEnsemble

ensemble = VotingEnsemble(
    models=[model1, model2, model3],
    weights=[0.4, 0.35, 0.25],
    voting='soft'
)

predictions = ensemble.predict(X_test)
```

### 6. SHAP Explainability

```python
from ds_agent_v0_7.automl.explainability import ExplainabilityEngine

explainer = ExplainabilityEngine()
explanations = explainer.explain(
    model=best_model,
    X=X_train,
    feature_names=feature_names
)

print("Top 10 Features:")
for feature, importance in explanations['feature_importance'][:10]:
    print(f"  {feature}: {importance:.4f}")
```

---

## 📦 Installation

### Prerequisites

- Python 3.8+
- scikit-learn 1.0+
- XGBoost, LightGBM, CatBoost
- Optuna

### Install Dependencies

```bash
# From the project root
pip install -r requirements.txt
```

### Required Packages

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
lightgbm>=3.3.0
catboost>=1.0.0
optuna>=3.0.0
shap>=0.40.0
joblib>=1.0.0
```

---

## 🚀 Usage

### Complete AutoML Pipeline

```python
from ds_agent_v0_7.automl import (
    ProblemDetector,
    SmartDataSplitter,
    MetaLearner,
    ModelPoolManager,
    TwoStageTrainer,
    ModelEvaluator,
    ExplainabilityEngine
)
import pandas as pd

# Load feature-engineered data (from v0.6)
df = pd.read_csv('feature_engineered_data.csv')
X = df.drop('target', axis=1)
y = df['target']

# Step 1: Detect problem type
detector = ProblemDetector()
problem_info = detector.detect(X, y)
print(f"Problem: {problem_info['problem_type']}")

# Step 2: Split data
splitter = SmartDataSplitter()
splits = splitter.split(X, y, problem_type=problem_info['problem_type'])

# Step 3: Get model recommendations (optional)
meta_learner = MetaLearner()
recommendations = meta_learner.recommend_models(
    splits['X_train'], 
    splits['y_train'],
    problem_type=problem_info['problem_type']
)

# Step 4: Train models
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

# Step 5: Evaluate and create ensemble
evaluator = ModelEvaluator(problem_type=problem_info['problem_type'])
evaluation = evaluator.evaluate(
    models=results['trained_models'],
    X_test=splits['X_test'],
    y_test=splits['y_test']
)

# Step 6: Generate explanations
explainer = ExplainabilityEngine()
explanations = explainer.explain(
    model=results['best_model'],
    X=splits['X_train'],
    feature_names=X.columns.tolist()
)

print(f"Best Model: {results['best_model_name']}")
print(f"Test Score: {evaluation['best_score']}")
print(f"Top Features: {explanations['feature_importance'][:5]}")
```

### Integrated Pipeline Usage

This module is automatically used by `main_pipeline_integrated.py`:

```bash
# Run complete pipeline (includes v0.7 AutoML)
python main_pipeline_integrated.py datasets/data.csv --target target_column
```

---

## 🎯 Model Pool

### Supported Algorithms

#### Classification Models

| Model | Use Case | Strengths |
|-------|----------|-----------|
| **XGBoost** | General purpose | Fast, accurate, handles missing values |
| **LightGBM** | Large datasets | Memory efficient, very fast |
| **CatBoost** | Categorical features | Automatic categorical encoding |
| **Random Forest** | Robustness | Stable, interpretable, no scaling needed |
| **Logistic Regression** | Baseline | Fast, interpretable, probabilistic |

#### Regression Models

| Model | Use Case | Strengths |
|-------|----------|-----------|
| **XGBoost** | General purpose | Excellent performance, regularization |
| **LightGBM** | Large datasets | Fast training, low memory |
| **CatBoost** | Mixed features | Handles categorical without encoding |
| **Random Forest** | Non-linear | Captures complex patterns |
| **Linear Regression** | Baseline | Fast, interpretable, linear relationships |

---

## ⚙️ Configuration

### TwoStageTrainer Configuration

```python
trainer = TwoStageTrainer(
    problem_type='classification',  # 'classification' or 'regression'
    
    # Optuna settings
    n_optuna_trials=50,           # Number of hyperparameter trials
    optuna_timeout=3600,          # Max time in seconds (1 hour)
    
    # Model selection
    top_n_for_tuning=3,           # Top N baseline models to tune
    
    # Training settings
    early_stopping_rounds=50,
    verbose=True
)
```

### ModelPoolManager Configuration

```python
pool = ModelPoolManager(
    problem_type='classification',
    
    # Custom model pool
    models_to_include=['XGBoost', 'LightGBM', 'RandomForest'],
    
    # Default hyperparameters override
    custom_params={
        'XGBoost': {
            'n_estimators': 200,
            'learning_rate': 0.05
        }
    }
)
```

### ExplainabilityEngine Configuration

```python
explainer = ExplainabilityEngine(
    max_samples=1000,        # Max samples for SHAP computation
    use_kmeans=True,        # Use k-means for large datasets
    plot_shap=True          # Generate SHAP plots
)
```

---

## 🔗 Integration

### Input Requirements

**From v0.6 (Feature Engineering)**:
```python
# Expected input format
feature_engineered_df = pd.read_csv('feature_engineered_data.csv')

# Should contain:
# - Engineered features
# - Encoded categorical variables
# - TF-IDF text features
# - Target variable
```

### Output Format

**Model Artifact** (`best_model.pkl`):
```python
import joblib

# Saved model
model = joblib.load('best_model.pkl')

# Make predictions
predictions = model.predict(X_new)
```

**Metadata JSON** (`model_metadata.json`):
```json
{
  "model_name": "XGBoost",
  "problem_type": "classification",
  "metrics": {
    "accuracy": 0.92,
    "f1_score": 0.90,
    "roc_auc": 0.95
  },
  "hyperparameters": {
    "n_estimators": 150,
    "max_depth": 8,
    "learning_rate": 0.05
  },
  "training_time": 125.3,
  "feature_importance": [
    {"feature": "feature1", "importance": 0.25},
    {"feature": "feature2", "importance": 0.18}
  ]
}
```

---

## 📊 Examples

### Example 1: Binary Classification

```python
from ds_agent_v0_7.automl import TwoStageTrainer
import pandas as pd

# Load churn dataset
df = pd.read_csv('customer_churn_engineered.csv')
X = df.drop('churned', axis=1)
y = df['churned']

# Train
trainer = TwoStageTrainer(problem_type='classification')
results = trainer.train(X_train, y_train, X_val, y_val)

print(f"Best Model: {results['best_model_name']}")
print(f"Validation Accuracy: {results['best_score']:.4f}")
```

### Example 2: Multi-class Classification

```python
# Load iris dataset
from sklearn.datasets import load_iris
iris = load_iris()
X, y = iris.data, iris.target

# Auto-detect problem
detector = ProblemDetector()
problem_info = detector.detect(X, y)
print(f"Task: {problem_info['task']}")  # Output: multiclass

# Train with Optuna
trainer = TwoStageTrainer(
    problem_type='classification',
    n_optuna_trials=100
)
results = trainer.train(X_train, y_train, X_val, y_val)
```

### Example 3: Regression

```python
# Load house prices dataset
df = pd.read_csv('house_prices_engineered.csv')
X = df.drop('price', axis=1)
y = df['price']

# Train regression models
trainer = TwoStageTrainer(problem_type='regression')
results = trainer.train(X_train, y_train, X_val, y_val)

print(f"Best Model: {results['best_model_name']}")
print(f"RMSE: {results['metrics']['rmse']:.2f}")
print(f"R²: {results['metrics']['r2']:.4f}")
```

---

## 📈 Performance

### Training Times (approximate)

| Dataset Size | Baseline Phase | Optuna Phase (50 trials) | Total |
|--------------|----------------|-------------------------|-------|
| Small (\u003c10K rows) | 5-10 sec | 2-5 min | \u003c6 min |
| Medium (10K-100K) | 30-60 sec | 10-20 min | \u003c25 min |
| Large (\u003e100K) | 2-5 min | 30-60 min | \u003c70 min |

### Optimization Tips

```python
# For faster training
trainer = TwoStageTrainer(
    n_optuna_trials=20,      # Reduce trials
    top_n_for_tuning=2       # Tune fewer models
)

# For better accuracy
trainer = TwoStageTrainer(
    n_optuna_trials=100,     # More trials
    top_n_for_tuning=5       # Tune more models
)
```

---

## 🛠 Troubleshooting

### Common Issues

**Issue**: Out of memory during Optuna optimization
```python
# Solution: Reduce max_samples for SHAP
explainer = ExplainabilityEngine(max_samples=500)
```

**Issue**: Training takes too long
```python
# Solution: Reduce Optuna trials and model pool
trainer = TwoStageTrainer(
    n_optuna_trials=20,
    top_n_for_tuning=2
)
pool = ModelPoolManager(
    models_to_include=['XGBoost', 'LightGBM']
)
```

**Issue**: Poor model performance
```python
# Solution: Increase Optuna trials, check feature engineering
trainer = TwoStageTrainer(n_optuna_trials=100)
# Also review v0.6 feature engineering quality
```

---

## 📚 Additional Resources

- **[Main Project README](../README.md)**: Full pipeline documentation
- **[v0.6 Feature Engineering](../ds_agent_v0_6/README.md)**: Previous stage
- **[v0.8 RL Optimization](../ds_agent_v0_8/README.md)**: Next stage
- **[Optuna Documentation](https://optuna.readthedocs.io/)**: Hyperparameter tuning
- **[SHAP Documentation](https://shap.readthedocs.io/)**: Model explainability

---

## 📄 License

This project is licensed under the MIT License. See the main project LICENSE file for details.

---

**Status**: Production-Ready ✅

The v0.7 AutoML Core Module is fully functional and integrated into the AI Data Science Employee pipeline, providing state-of-the-art automated machine learning capabilities.
