# 🔐 Enterprise AutoML Testing Strategy

## 1️⃣ Test Strategy Overview

### Principles
1. **Determinism First**: All tests must be reproducible with fixed seeds
2. **Fail Fast**: Critical failures terminate early with clear messages
3. **Graceful Degradation**: Non-critical issues log warnings and use fallbacks
4. **Auditability**: Every decision is traceable via logs/MLflow

### Test Layers
```
┌─────────────────────────────────────────────────┐
│  Layer 4: E2E Integration (API + Docker)        │
├─────────────────────────────────────────────────┤
│  Layer 3: Pipeline Regression (Snapshots)       │
├─────────────────────────────────────────────────┤
│  Layer 2: Failure-Mode & Adversarial            │
├─────────────────────────────────────────────────┤
│  Layer 1: Unit Tests (Per Module)               │
└─────────────────────────────────────────────────┘
```

### Seed Control Strategy
```python
# tests/conftest.py - Global seed fixture
GLOBAL_SEED = 42

@pytest.fixture(autouse=True)
def set_seeds():
    import random, numpy as np
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    
    # sklearn uses numpy's random state
    # XGBoost, LightGBM, CatBoost: pass seed in model params
    # Optuna: optuna.samplers.TPESampler(seed=GLOBAL_SEED)
```

---

## 2️⃣ Detailed Test Matrix

### v0.6 Feature Engineering

| Component | Test | Input | Expected | Edge Case |
|-----------|------|-------|----------|-----------|
| `InsightDrivenFeatureEngineer` | Interaction features | 2 numeric cols | Creates product col | Empty insights dict |
| | Temporal features | DateTime col | Creates month, quarter | Invalid dates |
| | Categorical encoding | Cat col | One-hot/frequency | High cardinality (>50) |
| | Log transform | Skewed numeric | Log1p applied | Zero/negative values |
| `ThreeStageFeatureSelector` | Variance filter | Near-constant col | Removed | All constant |
| | Correlation filter | r>0.95 pair | One removed | Perfect correlation |
| | Importance filter | RF importance | Top-k selected | All zero importance |
| | RFE | Large feature set | Optimal subset | <10 features |

### v0.7 AutoML Core

| Component | Test | Input | Expected | Edge Case |
|-----------|------|-------|----------|-----------|
| `ProblemDetector` | Binary detect | 2 unique targets | "binary_classification" | 1 unique value |
| | Regression detect | Float target | "regression" | Integer target |
| | Time-series | DatetimeIndex | "time_series_regression" | Unsorted dates |
| `SmartDataSplitter` | Stratified | Imbalanced classes | Proportional splits | 99:1 ratio |
| | Time-series | Temporal data | No future leakage | Gaps in dates |
| `MetaLearner` | Store experience | Run result | SQLite saved | Concurrent writes |
| | Cold start | Empty DB | Default fallback | DB corruption |
| `TwoStageTrainer` | Baseline | Clean data | CV scores | All models fail |
| | Optuna tuning | Top model | Better params | 0 trials |
| `ModelEvaluator` | Ensemble | Close scores | VotingEnsemble | Single model |
| `ExplainabilityEngine` | SHAP | Tree model | Summary plot | Linear model |

### v0.8 RL Optimization

| Component | Test | Input | Expected | Edge Case |
|-----------|------|-------|----------|-----------|
| `ExperienceReplayBuffer` | Add experience | SARS tuple | Stored | Max size exceeded |
| | Sample batch | Buffer | Random batch | Empty buffer |
| | Priority update | TD errors | Updated priorities | Zero priority |
| `ContextualBanditAgent` | Select action | State | Valid action | Unknown state |
| | Epsilon-greedy | ε=0 | Best action | ε=1 (random) |
| | UCB | Low counts | Exploration bonus | All equal |
| `QLearningAgent` | Q-update | SARS | Q-table updated | Terminal state |
| | Epsilon decay | Episode end | Lower epsilon | Min epsilon |
| `RLOptimizedAutoML` | Episode | Dataset | Best model | No valid models |

---

## 3️⃣ Sample pytest Code

### conftest.py (Global Fixtures)
```python
# tests/conftest.py
import pytest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path

GLOBAL_SEED = 42

@pytest.fixture(autouse=True)
def set_seeds():
    """Set all random seeds for reproducibility."""
    import random
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)

@pytest.fixture
def sample_classification_data():
    """Standard classification dataset."""
    np.random.seed(GLOBAL_SEED)
    n = 500
    X = pd.DataFrame({
        'numeric_1': np.random.randn(n),
        'numeric_2': np.random.randn(n) * 10,
        'category': np.random.choice(['A', 'B', 'C'], n),
        'date': pd.date_range('2020-01-01', periods=n, freq='D')
    })
    y = pd.Series((X['numeric_1'] + X['numeric_2'] > 0).astype(int), name='target')
    return X, y

@pytest.fixture
def sample_regression_data():
    """Standard regression dataset."""
    np.random.seed(GLOBAL_SEED)
    n = 500
    X = pd.DataFrame({
        'x1': np.random.randn(n),
        'x2': np.random.randn(n),
    })
    y = pd.Series(X['x1'] * 2 + X['x2'] + np.random.randn(n) * 0.1, name='target')
    return X, y

@pytest.fixture
def temp_output_dir():
    """Temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)

# Edge case datasets
@pytest.fixture
def tiny_dataset():
    """10 rows - tests minimum viable data."""
    np.random.seed(GLOBAL_SEED)
    return pd.DataFrame({'x': np.random.randn(10)}), pd.Series([0,1]*5)

@pytest.fixture
def imbalanced_dataset():
    """99:1 class imbalance."""
    np.random.seed(GLOBAL_SEED)
    X = pd.DataFrame({'x': np.random.randn(1000)})
    y = pd.Series([0]*990 + [1]*10)
    return X, y

@pytest.fixture
def all_categorical_dataset():
    """No numeric features."""
    np.random.seed(GLOBAL_SEED)
    n = 200
    return pd.DataFrame({
        'cat1': np.random.choice(['A', 'B'], n),
        'cat2': np.random.choice(['X', 'Y', 'Z'], n)
    }), pd.Series(np.random.randint(0, 2, n))

@pytest.fixture
def constant_features():
    """Features with zero variance."""
    n = 100
    return pd.DataFrame({
        'constant': [1.0] * n,
        'near_constant': [1.0] * 99 + [1.1],
        'normal': np.random.randn(n)
    }), pd.Series(np.random.randint(0, 2, n))
```

### Unit Test Examples
```python
# tests/test_v0_6_unit.py
import pytest
import pandas as pd
import numpy as np

class TestInsightDrivenFeatureEngineer:
    """Unit tests for feature creation."""
    
    def test_creates_interaction_features(self, sample_classification_data):
        X, y = sample_classification_data
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, features = engineer.engineer_features()
        
        # Should create some features
        assert X_new.shape[1] >= X.shape[1]
        assert len(features) > 0
    
    def test_handles_empty_insights(self, sample_classification_data):
        X, y = sample_classification_data
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        engineer = InsightDrivenFeatureEngineer(insights_report={}, dataset=X)
        X_new, features = engineer.engineer_features()
        
        # Should not crash, may create default features
        assert X_new is not None
    
    def test_handles_high_cardinality_categorical(self):
        """50+ unique values should use frequency encoding."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        X = pd.DataFrame({'high_card': [f'val_{i}' for i in range(100)]})
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should not explode into 100 one-hot columns
        assert X_new.shape[1] < 50


class TestThreeStageFeatureSelector:
    """Unit tests for feature selection."""
    
    def test_removes_constant_features(self, constant_features):
        X, y = constant_features
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        
        selector = ThreeStageFeatureSelector(X, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        # Constant column should be removed
        assert 'constant' not in X_selected.columns
    
    def test_handles_small_feature_set(self, sample_classification_data):
        X, y = sample_classification_data
        X_small = X[['numeric_1', 'numeric_2']]
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        
        selector = ThreeStageFeatureSelector(X_small, y, 'binary_classification')
        X_selected, log = selector.select_features()
        
        # Should keep at least 1 feature
        assert X_selected.shape[1] >= 1
```

### Failure-Mode Tests
```python
# tests/test_failure_modes.py
import pytest
import pandas as pd
import numpy as np

class TestFailureModes:
    """Adversarial and edge case tests."""
    
    def test_tiny_dataset_fails_gracefully(self, tiny_dataset):
        """10 rows should work or fail with clear message."""
        X, y = tiny_dataset
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        # Should either work or raise informative error
        try:
            results = trainer.stage1_baseline(X, y, cv=2)
            assert results is not None
        except ValueError as e:
            assert 'sample' in str(e).lower() or 'fold' in str(e).lower()
    
    def test_imbalanced_classification(self, imbalanced_dataset):
        """99:1 imbalance should not crash."""
        X, y = imbalanced_dataset
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, 'binary_classification')
        
        # Both classes should be in train and test
        assert len(np.unique(splits['y_train'])) == 2
        assert len(np.unique(splits['y_test'])) == 2
    
    def test_all_categorical_dataset(self, all_categorical_dataset):
        """No numeric features should work."""
        X, y = all_categorical_dataset
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should encode categoricals
        assert X_new.select_dtypes(include=[np.number]).shape[1] > 0
    
    def test_missing_values_handled(self):
        """Missing values should not crash pipeline."""
        X = pd.DataFrame({
            'with_na': [1, 2, np.nan, 4, 5],
            'normal': [1, 2, 3, 4, 5]
        })
        y = pd.Series([0, 1, 0, 1, 0])
        
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_new, _ = engineer.engineer_features()
        
        # Should handle NaN
        assert not X_new.isna().all().any()
    
    def test_rl_cold_start(self, temp_output_dir):
        """RL with no prior experience should work."""
        from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
        
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / 'rl.db'),
            agent_path=str(temp_output_dir / 'agents')
        )
        
        profile = {'n_rows': 100, 'n_cols': 10}
        ep_id = rl.start_episode(profile)
        
        assert ep_id is not None
        
        # Should select action even with no history
        model = rl.select_model()
        assert model in rl.actions
    
    def test_experience_buffer_overflow(self, temp_output_dir):
        """Buffer should evict old experiences."""
        from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
        
        buffer = ExperienceReplayBuffer(
            db_path=str(temp_output_dir / 'exp.db'),
            max_size=10
        )
        
        # Add 20 experiences
        for i in range(20):
            buffer.add_experience({'i': i}, 'action', 1.0, {'i': i+1})
        
        stats = buffer.get_statistics()
        assert stats['total_experiences'] <= 10
```

### Regression Tests (Snapshot)
```python
# tests/test_regression.py
import pytest
import pandas as pd
import numpy as np
import json
import hashlib

def hash_dataframe(df: pd.DataFrame) -> str:
    """Create deterministic hash of DataFrame."""
    return hashlib.md5(
        pd.util.hash_pandas_object(df).values.tobytes()
    ).hexdigest()

class TestRegressionSnapshots:
    """Ensure deterministic outputs across runs."""
    
    def test_feature_engineering_determinism(self, sample_classification_data):
        """Same input should produce same output."""
        X, y = sample_classification_data
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        
        # Run twice
        eng1 = InsightDrivenFeatureEngineer(dataset=X.copy())
        X1, f1 = eng1.engineer_features()
        
        eng2 = InsightDrivenFeatureEngineer(dataset=X.copy())
        X2, f2 = eng2.engineer_features()
        
        # Should be identical
        assert hash_dataframe(X1) == hash_dataframe(X2)
        assert f1 == f2
    
    def test_model_selection_determinism(self, sample_classification_data):
        """Same data should select same model."""
        X, y = sample_classification_data
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        
        pool = ModelPoolManager('binary_classification')
        trainer = TwoStageTrainer(pool, 'binary_classification')
        
        # Train twice
        r1 = trainer.stage1_baseline(X, y, cv=3)
        r2 = trainer.stage1_baseline(X, y, cv=3)
        
        # Rankings should match
        order1 = sorted(r1.keys(), key=lambda k: r1[k]['mean_cv_score'], reverse=True)
        order2 = sorted(r2.keys(), key=lambda k: r2[k]['mean_cv_score'], reverse=True)
        
        assert order1 == order2
```

---

## 4️⃣ CI Execution Order

```yaml
# .github/workflows/test.yml
name: AutoML Tests

on: [push, pull_request]

jobs:
  unit-tests:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.10', '3.11']
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      
      - name: Install dependencies
        run: pip install -r requirements_complete.txt
      
      - name: 1. Unit Tests (Fast)
        run: pytest tests/test_v0_6_unit.py tests/test_v0_7_unit.py tests/test_v0_8_unit.py -v --tb=short
      
      - name: 2. Failure Mode Tests
        run: pytest tests/test_failure_modes.py -v --tb=short
      
      - name: 3. Regression Tests
        run: pytest tests/test_regression.py -v --tb=short
      
      - name: 4. Integration Tests (Slow)
        run: pytest tests/test_integration.py -v --tb=short -x
      
  api-tests:
    runs-on: ubuntu-latest
    needs: unit-tests
    steps:
      - uses: actions/checkout@v4
      - name: Build and test API
        run: |
          docker-compose build
          docker-compose up -d
          sleep 10
          curl -f http://localhost:8000/health
          docker-compose down
```

### Execution Order Rationale
1. **Unit Tests (30s)**: Fastest, catch basic bugs
2. **Failure Mode (1m)**: Edge cases before integration
3. **Regression (2m)**: Determinism check
4. **Integration (5m)**: Full pipeline
5. **API (3m)**: Deployment validation

---

## 5️⃣ Red Flags (System Instability)

| Red Flag | Severity | Action |
|----------|----------|--------|
| Non-deterministic test failures | 🔴 CRITICAL | Fix seed control |
| Model scores vary >5% across runs | 🔴 CRITICAL | Check random state |
| Memory grows during batch training | 🟡 WARNING | Profile, add cleanup |
| RL reward oscillates wildly | 🟡 WARNING | Reduce learning rate |
| MetaLearner recommends wrong type | 🟡 WARNING | Check profile features |
| SHAP plots differ per run | 🟠 MEDIUM | Seed SHAP sampler |
| Optuna trials timeout | 🟠 MEDIUM | Reduce search space |
| Experience buffer slow at scale | 🟠 MEDIUM | Index SQLite |
| API prediction latency >500ms | 🟡 WARNING | Cache model |
| Docker build >10 minutes | 🟠 MEDIUM | Layer optimization |

### Instability Detection Script
```python
# scripts/check_stability.py
def check_determinism(runs=3):
    """Run pipeline multiple times, compare outputs."""
    hashes = []
    for i in range(runs):
        result = run_pipeline('test_data.csv', seed=42)
        hashes.append(hash(result['best_model_name']))
    
    if len(set(hashes)) > 1:
        print("🔴 NON-DETERMINISTIC: Different models selected!")
        return False
    print("✅ DETERMINISTIC: Same model selected")
    return True
```

---

## Success Criteria Checklist

- [ ] All unit tests pass with fixed seed
- [ ] Regression tests produce identical hashes
- [ ] Failure mode tests degrade gracefully
- [ ] CI pipeline completes <15 minutes
- [ ] API responds to /health within 5s of startup
- [ ] Same dataset produces same model ranking
- [ ] RL agents converge (reward increases over episodes)
- [ ] MLflow logs all decisions for audit
