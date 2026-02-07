"""
Global pytest fixtures for AutoML pipeline testing.

Provides:
- Seed control for reproducibility
- Sample datasets (classification, regression, edge cases)
- Temporary directories for test outputs
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ==================== Global Seed ====================
GLOBAL_SEED = 42


@pytest.fixture(autouse=True)
def set_seeds():
    """Set all random seeds for reproducibility."""
    import random
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    
    # Set environment variable for libraries that use it
    import os
    os.environ['PYTHONHASHSEED'] = str(GLOBAL_SEED)


@pytest.fixture
def global_seed():
    """Provide global seed to tests."""
    return GLOBAL_SEED


# ==================== Standard Datasets ====================

@pytest.fixture
def sample_classification_data():
    """Standard binary classification dataset (500 rows)."""
    np.random.seed(GLOBAL_SEED)
    n = 500
    
    X = pd.DataFrame({
        'numeric_1': np.random.randn(n),
        'numeric_2': np.random.randn(n) * 10 + 5,
        'numeric_3': np.random.exponential(2, n),
        'category_low': np.random.choice(['A', 'B', 'C'], n),
        'category_high': np.random.choice([f'cat_{i}' for i in range(20)], n),
    })
    
    # Target based on numeric features
    y = pd.Series(
        ((X['numeric_1'] + X['numeric_2'] / 10) > 0).astype(int),
        name='target'
    )
    
    return X, y


@pytest.fixture
def sample_regression_data():
    """Standard regression dataset (500 rows)."""
    np.random.seed(GLOBAL_SEED)
    n = 500
    
    X = pd.DataFrame({
        'x1': np.random.randn(n),
        'x2': np.random.randn(n),
        'x3': np.random.uniform(0, 10, n),
    })
    
    # Linear relationship with noise
    y = pd.Series(
        X['x1'] * 2 + X['x2'] * 0.5 + X['x3'] * 0.1 + np.random.randn(n) * 0.5,
        name='target'
    )
    
    return X, y


@pytest.fixture
def sample_multiclass_data():
    """Multiclass classification dataset (3 classes)."""
    np.random.seed(GLOBAL_SEED)
    n = 600
    
    X = pd.DataFrame({
        'x1': np.random.randn(n),
        'x2': np.random.randn(n),
    })
    
    y = pd.Series(np.random.choice([0, 1, 2], n), name='target')
    
    return X, y


@pytest.fixture
def sample_timeseries_data():
    """Time-series regression dataset with date index."""
    np.random.seed(GLOBAL_SEED)
    n = 365
    
    dates = pd.date_range('2023-01-01', periods=n, freq='D')
    
    X = pd.DataFrame({
        'feature_1': np.random.randn(n).cumsum(),
        'feature_2': np.sin(np.arange(n) * 2 * np.pi / 30),  # Monthly pattern
        'day_of_week': dates.dayofweek,
    }, index=dates)
    
    y = pd.Series(
        X['feature_1'] * 0.5 + X['feature_2'] * 10 + np.random.randn(n),
        name='target',
        index=dates
    )
    
    return X.reset_index(drop=True), y.reset_index(drop=True)


# ==================== Edge Case Datasets ====================

@pytest.fixture
def tiny_dataset():
    """Minimal dataset (10 rows) - tests minimum viable data."""
    np.random.seed(GLOBAL_SEED)
    X = pd.DataFrame({
        'x': np.random.randn(10),
        'cat': np.random.choice(['A', 'B'], 10)
    })
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], name='target')
    return X, y


@pytest.fixture
def imbalanced_dataset():
    """Heavily imbalanced dataset (99:1 ratio)."""
    np.random.seed(GLOBAL_SEED)
    n = 1000
    X = pd.DataFrame({
        'x1': np.random.randn(n),
        'x2': np.random.randn(n),
    })
    y = pd.Series([0] * 990 + [1] * 10, name='target')
    
    # Shuffle
    idx = np.random.permutation(n)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


@pytest.fixture
def all_categorical_dataset():
    """Dataset with only categorical features."""
    np.random.seed(GLOBAL_SEED)
    n = 200
    X = pd.DataFrame({
        'cat1': np.random.choice(['A', 'B', 'C'], n),
        'cat2': np.random.choice(['X', 'Y', 'Z'], n),
        'cat3': np.random.choice(['Low', 'Medium', 'High'], n),
    })
    y = pd.Series(np.random.randint(0, 2, n), name='target')
    return X, y


@pytest.fixture
def high_cardinality_dataset():
    """Dataset with high-cardinality categorical (100+ unique values)."""
    np.random.seed(GLOBAL_SEED)
    n = 500
    X = pd.DataFrame({
        'numeric': np.random.randn(n),
        'high_card': [f'id_{i % 100}' for i in range(n)],
        'very_high_card': [f'uuid_{i}' for i in range(n)],  # All unique
    })
    y = pd.Series(np.random.randint(0, 2, n), name='target')
    return X, y


@pytest.fixture
def constant_features():
    """Dataset with constant and near-constant features."""
    np.random.seed(GLOBAL_SEED)
    n = 100
    X = pd.DataFrame({
        'constant': [1.0] * n,
        'near_constant': [1.0] * 99 + [1.001],
        'binary_rare': [0] * 99 + [1],
        'normal': np.random.randn(n),
    })
    y = pd.Series(np.random.randint(0, 2, n), name='target')
    return X, y


@pytest.fixture
def missing_values_dataset():
    """Dataset with various missing value patterns."""
    np.random.seed(GLOBAL_SEED)
    n = 200
    
    X = pd.DataFrame({
        'no_missing': np.random.randn(n),
        'some_missing': np.where(np.random.rand(n) > 0.8, np.nan, np.random.randn(n)),
        'half_missing': np.where(np.random.rand(n) > 0.5, np.nan, np.random.randn(n)),
        'cat_missing': np.where(np.random.rand(n) > 0.9, np.nan, 
                                np.random.choice(['A', 'B'], n)),
    })
    y = pd.Series(np.random.randint(0, 2, n), name='target')
    return X, y


@pytest.fixture
def correlated_features():
    """Dataset with highly correlated features."""
    np.random.seed(GLOBAL_SEED)
    n = 200
    base = np.random.randn(n)
    
    X = pd.DataFrame({
        'base': base,
        'corr_099': base + np.random.randn(n) * 0.01,  # r ≈ 0.99
        'corr_095': base + np.random.randn(n) * 0.1,    # r ≈ 0.95
        'corr_080': base + np.random.randn(n) * 0.5,    # r ≈ 0.80
        'independent': np.random.randn(n),
    })
    y = pd.Series((base > 0).astype(int), name='target')
    return X, y


# ==================== Utility Fixtures ====================

@pytest.fixture
def temp_output_dir():
    """Temporary directory for test outputs (cleaned up after test)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_insights():
    """Sample v0.5 insights for feature engineering."""
    return {
        'correlations': [
            {'feature1': 'numeric_1', 'feature2': 'numeric_2', 'correlation': 0.8}
        ],
        'distributions': {
            'numeric_1': {'skewness': 0.1, 'kurtosis': 3.0},
            'numeric_3': {'skewness': 2.5, 'kurtosis': 10.0}  # Skewed
        },
        'categories': {
            'category_low': {
                'cardinality': 3,
                'dominant_category': 'A',
                'dominant_pct': 0.45
            }
        }
    }


# ==================== Parameterized Fixtures ====================

@pytest.fixture(params=['binary_classification', 'multiclass_classification', 'regression'])
def problem_type(request):
    """Parameterized problem type for testing all modes."""
    return request.param


@pytest.fixture(params=[10, 100, 1000])
def dataset_size(request):
    """Parameterized dataset size."""
    return request.param
