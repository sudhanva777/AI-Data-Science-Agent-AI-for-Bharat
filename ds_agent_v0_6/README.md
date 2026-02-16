# DS Agent v0.6 — Feature Engineering Module

[![Version](https://img.shields.io/badge/version-0.6-blue.svg)](https://github.com/sudhanva777/AI-Data-Science-Employee)
[![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Integration](#integration)
- [Examples](#examples)

---

## 🎯 Overview

**DS Agent v0.6** is the **Feature Engineering Module** that transforms raw data into ML-ready features based on insights from v0.5. It combines rule-based transformations with intelligent feature creation driven by discovered patterns and relationships.

### Purpose

Create high-quality features automatically based on insights, statistical relationships, and domain knowledge.

### Key Capabilities

- **Insight-Driven Feature Creation**: Generates features from v0.5 insights automatically
- **TF-IDF Text Feature Extraction**: Automatic text vectorization ⭐ **NEW**
- **Domain-Aware Transformations**: Smart encoding based on data characteristics
- **Three-Stage Feature Selection**: Filter → Embedded → Wrapper methods
- **Metadata Tracking**: Complete audit trail of feature transformations

---

## 🏗️ Architecture

### Feature Engineering Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                  Input: Cleaned Data + Insights              │
│                  (from v0.3 + v0.5)                          │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: Insight-Driven Feature Creation                    │
│  ┌─────────────────────────────────────────────┐            │
│  │ • Correlation-based features                │            │
│  │ • Interaction features                      │            │
│  │ • Polynomial features                       │            │
│  │ • Binning features                          │            │
│  │ • Aggregation features                      │            │
│  └─────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2: Text Feature Extraction (TF-IDF) ⭐ NEW            │
│  ┌─────────────────────────────────────────────┐            │
│  │ • Auto-detect text columns                  │            │
│  │ • TfidfVectorizer                           │            │
│  │ • Configurable max_features                 │            │
│  │ • Document frequency filtering              │            │
│  └─────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3: Encoding & Transformation                          │
│  ┌─────────────────────────────────────────────┐            │
│  │ • One-hot encoding (low cardinality)        │            │
│  │ • Target encoding (high cardinality)        │            │
│  │ • Numeric scaling                           │            │
│  └─────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4: Three-Stage Feature Selection                      │
│  ┌─────────────────────────────────────────────┐            │
│  │ 1. Filter Methods                           │            │
│  │    - Variance threshold                     │            │
│  │    - Correlation screening                  │            │
│  │                                             │            │
│  │ 2. Embedded Methods                         │            │
│  │    - Tree-based importance                  │            │
│  │    - L1 regularization                      │            │
│  │                                             │            │
│  │ 3. Wrapper Methods                          │            │
│  │    - Recursive Feature Elimination (RFE)    │            │
│  │    - Sequential selection                   │            │
│  └─────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Output: Engineered Features + Metadata                      │
│  • feature_engineered_df.csv                                 │
│  • feature_metadata.json                                     │
│  • preprocessor.pkl (for production inference)               │
└─────────────────────────────────────────────────────────────┘
```

### Core Components

#### 1. **InsightDrivenCreator** (`insight_driven_creator.py`)
- Feature creation based on v0.5 insights
- TF-IDF text feature extraction ⭐ **NEW**
- Domain-aware transformations
- Categorical encoding (one-hot, target)
- Polynomial feature generation

#### 2. **FeatureSelector** (`feature_selector.py`)
- Three-stage selection pipeline
- Configurable thresholds
- Importance ranking
- Correlation analysis

#### 3. **Run Manager** (`utils/run_manager.py`)
- Creates unique, timestamped run directories
- Resolves absolute paths for artifacts
- Ensures output isolation for concurrent runs

#### 4. **Context Manager** (`utils/context_manager.py`)
- Global thread-safe singleton state
- Manages pipeline context (target column, run dir)
- Accessible from any downstream component

---

## ✨ Features

### 1. Insight-Driven Feature Creation

Automatically creates features based on insights from v0.5:

**Correlation-Based Features**:
```python
# If insight detects high correlation between 'tenure' and 'loyalty_score'
# Creates: tenure_loyalty_interaction = tenure * loyalty_score
```

**Interaction Features**:
```python
# If insight suggests relationship between 'age' and 'income'
# Creates: age_income_ratio = age / (income + 1)
```

**Polynomial Features**:
```python
# For key numeric variables
# Creates: feature^2, feature^3
```

**Binning Features**:
```python
# For continuous variables with patterns
# Creates: age_group, income_bracket
```

### 2. TF-IDF Text Feature Extraction ⭐ **NEW**

Automatic text vectorization for textual columns:

```python
# Example: 'description' column
# Output: tfidf_description_word1, tfidf_description_word2, ...

# Configuration:
{
  "text_features": {
    "enabled": true,
    "columns_processed": ["description", "title"],
    "max_features": 50,
    "min_df": 2,
    "max_df": 0.95,
    "total_features": 50
  }
}
```

**Features**:
- Auto-detects text columns (high cardinality, string type)
- Configurable feature limits
- Document frequency filtering
- Preserves vectorizer for production inference

### 3. Smart Encoding

**One-Hot Encoding** (low cardinality):
```python
# For categorical variables with < 10 unique values
# Example: ['red', 'blue', 'green']
# Output: color_red, color_blue, color_green
```

**Target Encoding** (high cardinality):
```python
# For categorical variables with >= 10 unique values
# Example: city names (1000+ unique)
# Output: city_target_encoded (mean of target per category)
```

### 4. Three-Stage Feature Selection

#### Stage 1: Filter Methods
- Removes low-variance features
- Filters highly correlated features
- Fast, model-agnostic

#### Stage 2: Embedded Methods
- Tree-based feature importance
- L1 regularization (Lasso)
- Model-specific importance

#### Stage 3: Wrapper Methods
- Recursive Feature Elimination (RFE)
- Sequential forward/backward selection
- Optimizes for target metric

### 5. Metadata Tracking

Complete audit trail of all transformations:

```json
{
  "feature_creation": {
    "correlation_features": 12,
    "interaction_features": 8,
    "polynomial_features": 15,
    "binning_features": 5
  },
  "text_features": {
    "enabled": true,
    "columns_processed": ["description"],
    "total_features": 50
  },
  "encoding": {
    "one_hot_columns": ["type", "rating"],
    "target_encoded_columns": ["country", "director"]
  },
  "selection": {
    "original_features": 150,
    "selected_features": 45,
    "selection_methods": ["filter", "embedded", "wrapper"]
  }
}
```

---

## 📦 Installation

### Prerequisites

- Python 3.8+
- scikit-learn 0.24+

### Install Dependencies

```bash
# From the ds_agent_v0_6 directory
pip install -r ../requirements.txt
```

### Required Packages

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
joblib>=1.0.0
```

---

## 🚀 Usage

### Basic Usage

```python
from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureCreator
from ds_agent_v0_6.feature_engineering.feature_selector import FeatureSelector
import pandas as pd
import json

# Load cleaned data and insights
df = pd.read_csv('cleaned_data.csv')
with open('insights_v05.json', 'r') as f:
    insights = json.load(f)

# Step 1: Create features
creator = InsightDrivenFeatureCreator(
    target_column='target',
    text_features_config={
        'enabled': True,
        'max_features': 50,
        'min_df': 2
    }
)

df_features, creation_metadata = creator.create_features(
    df=df,
    insights=insights
)

print(f"Original features: {len(df.columns)}")
print(f"After creation: {len(df_features.columns)}")

# Step 2: Select features
selector = FeatureSelector(
    target_column='target',
    problem_type='classification'
)

df_selected, selection_metadata = selector.select_features(
    df=df_features,
    target=df_features['target']
)

print(f"Selected features: {len(df_selected.columns)}")
```

### Complete Pipeline Integration

```python
# Used automatically in main_pipeline_integrated.py
from ds_agent_v0_6.feature_engineering import create_and_select_features

# This function:
# 1. Creates features from insights
# 2. Applies TF-IDF to text columns
# 3. Encodes categorical variables
# 4. Selects best features
# 5. Saves metadata and preprocessor

df_final, metadata = create_and_select_features(
    df=cleaned_df,
    insights=v05_insights,
    target=target_column,
    output_dir='outputs/run_xyz'
)
```

### Text Feature Configuration

```python
# Custom TF-IDF settings
creator = InsightDrivenFeatureCreator(
    target_column='target',
    text_features_config={
        'enabled': True,
        'max_features': 100,  # Top 100 terms
        'min_df': 3,          # Minimum document frequency
        'max_df': 0.9,        # Maximum document frequency
        'ngram_range': (1, 2) # Unigrams and bigrams
    }
)
```

### Feature Selection Configuration

```python
selector = FeatureSelector(
    target_column='target',
    problem_type='classification',  # or 'regression'
    
    # Filter method settings
    variance_threshold=0.01,
    correlation_threshold=0.95,
    
    # Embedded method settings
    tree_importance_threshold=0.01,
    
    # Wrapper method settings
    use_rfe=True,
    rfe_n_features=50
)
```

---

## 📚 API Reference

### InsightDrivenFeatureCreator

#### Constructor

```python
InsightDrivenFeatureCreator(
    target_column: str,
    text_features_config: dict = None,
    polynomial_degree: int = 2,
    max_one_hot_cardinality: int = 10
)
```

**Parameters**:
- `target_column`: Name of target variable
- `text_features_config`: TF-IDF configuration dict
- `polynomial_degree`: Degree for polynomial features (default: 2)
- `max_one_hot_cardinality`: Max unique values for one-hot encoding (default: 10)

#### Methods

**create_features()**

```python
def create_features(
    df: pd.DataFrame,
    insights: dict
) -> Tuple[pd.DataFrame, dict]:
    """
    Creates features based on insights.
    
    Returns:
        - df_engineered: DataFrame with new features
        - metadata: Dictionary with creation details
    """
```

### FeatureSelector

#### Constructor

```python
FeatureSelector(
    target_column: str,
    problem_type: str,  # 'classification' or 'regression'
    variance_threshold: float = 0.01,
    correlation_threshold: float = 0.95
)
```

#### Methods

**select_features()**

```python
def select_features(
    df: pd.DataFrame,
    target: pd.Series,
    max_features: int = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Selects best features using three-stage pipeline.
    
    Returns:
        - df_selected: DataFrame with selected features
        - metadata: Dictionary with selection details
    """
```

---

## 🔗 Integration

### Input Requirements

**From v0.3 (Cleaned Data)**:
```python
cleaned_df = pd.read_csv('cleaned_data.csv')
```

**From v0.5 (Insights)**:
```json
{
  "insights": [
    {
      "category": "correlation",
      "text": "High correlation (0.87) between tenure and loyalty_score",
      "confidence": 0.95
    }
  ],
  "recommendations": [...]
}
```

### Output Format

**Feature-Engineered DataFrame**:
```csv
# Original features + engineered features
show_id,type_Movie,type_TV_Show,release_year_binned,tenure_loyalty_interaction,tfidf_description_drama,tfidf_description_action,...
```

**Metadata JSON**:
```json
{
  "timestamp": "2026-02-08T10:30:00",
  "original_features": 15,
  "created_features": 85,
  "selected_features": 45,
  "text_features": {
    "enabled": true,
    "columns_processed": ["description"],
    "total_features": 50
  },
  "feature_list": ["feature1", "feature2", ...]
}
```

**Preprocessor Artifact**:
```python
# Saved as preprocessor.pkl
# Contains all transformers for production inference:
# - TfidfVectorizer
# - OneHotEncoder
# - TargetEncoder
# - Scaler
```

---

## 📊 Examples

### Example 1: Netflix Dataset

```python
# Load data
df = pd.read_csv('netflix_titles.csv')

# Configure for text-heavy dataset
creator = InsightDrivenFeatureCreator(
    target_column='type',
    text_features_config={
        'enabled': True,
        'max_features': 100,  # More features for rich text
        'min_df': 5,
        'max_df': 0.8
    }
)

# Create features
df_features, metadata = creator.create_features(df, insights)

print(f"Text features created: {metadata['text_features']['total_features']}")
print(f"Columns processed: {metadata['text_features']['columns_processed']}")
```

### Example 2: Structured Data (Minimal Text)

```python
# For datasets without much text
creator = InsightDrivenFeatureCreator(
    target_column='churn',
    text_features_config={'enabled': False}  # Disable TF-IDF
)

df_features, metadata = creator.create_features(df, insights)
```

### Example 3: Feature Selection Only

```python
# If you have pre-engineered features
selector = FeatureSelector(
    target_column='target',
    problem_type='classification'
)

df_selected, metadata = selector.select_features(
    df=df_engineered,
    target=df_engineered['target'],
    max_features=50  # Select top 50 features
)

print(f"Feature importance rankings:")
for feature, score in metadata['feature_importance'].items():
    print(f"  {feature}: {score:.3f}")
```

---

## 🎯 Best Practices

### 1. Text Feature Configuration

```python
# For large text corpora (e.g., product descriptions)
text_config = {
    'enabled': True,
    'max_features': 200,
    'min_df': 10,        # Ignore rare terms
    'max_df': 0.7,       # Ignore very common terms
    'ngram_range': (1, 2)  # Include bigrams
}

# For short text (e.g., categories, tags)
text_config = {
    'enabled': True,
    'max_features': 50,
    'min_df': 2,
    'max_df': 0.95
}
```

### 2. Encoding Strategy

```python
# Automatic based on cardinality:
# - < 10 unique values → One-hot encoding
# - >= 10 unique values → Target encoding

# Override if needed:
creator = InsightDrivenFeatureCreator(
    target_column='target',
    max_one_hot_cardinality=15  # Increase threshold
)
```

### 3. Feature Selection Tuning

```python
# Aggressive selection (fewer features)
selector = FeatureSelector(
    variance_threshold=0.05,  # Higher threshold
    correlation_threshold=0.9,  # More strict
    tree_importance_threshold=0.02
)

# Conservative selection (keep more features)
selector = FeatureSelector(
    variance_threshold=0.001,
    correlation_threshold=0.98,
    tree_importance_threshold=0.005
)
```

---

## 🛠 Troubleshooting

### Common Issues

**Issue**: Memory error with TF-IDF
```python
# Solution: Reduce max_features
text_config = {
    'enabled': True,
    'max_features': 50,  # Reduce from 100
    'min_df': 5          # Increase to filter more
}
```

**Issue**: Too many one-hot encoded columns
```python
# Solution: Increase cardinality threshold for target encoding
creator = InsightDrivenFeatureCreator(
    target_column='target',
    max_one_hot_cardinality=5  # Lower threshold → more target encoding
)
```

**Issue**: No features selected
```python
# Solution: Relax thresholds
selector = FeatureSelector(
    variance_threshold=0.0001,  # Very low
    correlation_threshold=0.99,  # Less strict
    tree_importance_threshold=0.001
)
```

---

## 📈 Performance

- **TF-IDF Vectorization**: O(n * m) where n = documents, m = vocabulary
- **Feature Selection**: O(n * f²) where f = number of features
- **Recommended**: For > 100K rows, consider sampling for feature selection

---

## 📚 Additional Resources

- **[Main Project README](../README.md)**: Full pipeline documentation
- **[v0.5 Insights README](../ds_agent_v0_5/README.md)**: Insight generation
- **[v0.7 AutoML README](../ds_agent_v0_7/README.md)**: Model training

---

## 📄 License

This project is licensed under the MIT License. See the main project LICENSE file for details.

---

**Status**: Production-Ready ✅

The v0.6 Feature Engineering Module is fully functional and integrated into the AI Data Science Employee pipeline, with TF-IDF text feature extraction capabilities.
