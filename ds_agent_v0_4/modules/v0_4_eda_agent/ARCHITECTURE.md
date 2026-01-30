# v0.4 EDA Agent - Architecture Documentation

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        AI Data Science Employee                         │
│                              Pipeline v0.4                              │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌─────────┐
│   v0.1 Data     │→ │   v0.2 Quality  │→ │   v0.3 Auto     │→ │  v0.4   │
│   Profiler      │  │   Gatekeeper    │  │   Cleaner       │  │   EDA   │
└─────────────────┘  └─────────────────┘  └─────────────────┘  └─────────┘
       ↓                      ↓                     ↓                ↓
    Schema            Quality Flags         Cleaned Data      Insights &
    Statistics        Validation Rules      Metadata          Hypotheses
```

### v0.4 Internal Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                          EDAControllerAgent                               │
│                          (Main Orchestrator)                              │
└───────────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
        ▼                           ▼                           ▼
┌───────────────┐         ┌──────────────────┐        ┌─────────────────┐
│   Context     │         │    Statistical   │        │  Intelligence   │
│   Layer       │         │    Analyzers     │        │  Layer (LLM)    │
└───────────────┘         └──────────────────┘        └─────────────────┘
        │                          │                           │
        ▼                          ▼                           ▼
┌───────────────┐         ┌──────────────────┐        ┌─────────────────┐
│ ContextAgent  │         │ Univariate       │        │ Hypothesis      │
│               │         │ Bivariate        │        │ Generator       │
│ Profiling     │         │ Multivariate     │        │                 │
│ Summary       │         │ TimeSeriesAnalyz │        │ Insight         │
│               │         │ [+ specialized]  │        │ Narrator        │
└───────────────┘         └──────────────────┘        └─────────────────┘
        │                          │                           │
        └──────────────────────────┼───────────────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │  Insight Prioritizer │
                        │  Guardrails         │
                        │  Validator          │
                        └─────────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   EDA Report (JSON) │
                        └─────────────────────┘
```

## Component Details

### 1. EDAControllerAgent (Orchestrator)

**Responsibilities:**
- Coordinate all agents and analyzers
- Manage execution flow
- Handle state and errors
- Compile final report

**Key Methods:**
```python
execute(data, context, v01_profile, v02_quality, v03_cleaned_meta)
    └─> _execute_context_processing()
    └─> _execute_profiling_summary()
    └─> _execute_univariate_analysis()
    └─> _execute_bivariate_analysis()
    └─> _execute_multivariate_analysis()
    └─> _execute_specialized_analysis()
    └─> _generate_hypotheses()
    └─> _generate_insights()
    └─> _prioritize_insights()
    └─> _run_guardrails()
    └─> _compile_report()
```

### 2. Context Layer

#### ContextAgent
**Input:** DataFrame + AnalysisContext
**Output:** Processed context, feature priorities, analysis roadmap

**Algorithm:**
1. Detect data characteristics (time series, geo, text)
2. Identify target variable type
3. Score and prioritize features
4. Create analysis roadmap

#### ProfilingSummaryAgent
**Input:** DataFrame + v0.1/v0.2/v0.3 outputs
**Output:** Consolidated profile

**Integration Points:**
- v0.1: Schema, statistics
- v0.2: Quality flags
- v0.3: Cleaning transformations

### 3. Statistical Analyzers

#### UnivariateAnalyzer
**Analysis:**
- Numeric: mean, median, std, skewness, kurtosis, outliers
- Categorical: mode, entropy, cardinality, value counts

**Output:**
```json
{
  "numeric_features": {
    "age": {
      "mean": 45.2,
      "outliers": 23,
      "skewness": 0.5
    }
  },
  "categorical_features": {
    "gender": {
      "entropy": 0.98,
      "mode": "Female"
    }
  }
}
```

#### BivariateAnalyzer
**Analysis:**
- Numeric-Numeric: Pearson/Spearman correlation
- Numeric-Categorical: ANOVA, group statistics
- Categorical-Categorical: Chi-square, Cramér's V

**Output:**
```json
{
  "correlations": {
    "pairs": [
      {
        "feature1": "income",
        "feature2": "spending",
        "pearson_correlation": 0.78,
        "is_significant": true
      }
    ]
  },
  "feature_vs_target": { /* relationships */ }
}
```

#### MultivariateAnalyzer
**Analysis:**
- PCA: Dimensionality reduction
- K-Means: Cluster detection

**Output:**
```json
{
  "pca": {
    "n_components_90pct": 5,
    "explained_variance_ratio": [0.42, 0.25, ...]
  },
  "clustering": {
    "optimal_k": 3,
    "cluster_sizes": {0: 342, 1: 289, 2: 369}
  }
}
```

### 4. Intelligence Layer (LLM)

#### HypothesisGeneratorAgent
**Uses:** LLM template "hypothesis_generation"
**Input:** Dataset summary, current findings, business context
**Output:** List of testable hypotheses

**Example Output:**
```
1. Customers with >2 products have significantly lower churn rates
2. Account tenure shows non-linear relationship with balance
3. Regional differences may explain variance in credit scores
```

#### InsightNarratorAgent
**Uses:** LLM template "insight_narration"
**Input:** Statistical results, business context
**Output:** Natural language insights

**Example Transformation:**
```
Statistical: {"pearson_correlation": 0.82, "p_value": 0.001}
       ↓
Narrative: "Income shows a strong positive correlation with spending 
           (r=0.82, p<0.001), suggesting higher-income customers 
           contribute significantly more revenue. Consider targeted 
           campaigns for this segment."
```

### 5. Validation & Prioritization

#### InsightPrioritizer
**Scoring Factors:**
- Business relevance (target-related: +5)
- Statistical significance
- Insight type (correlation, clustering, etc.)
- Explicit priority from context

**Priority Tiers:**
- Critical: Top 20%
- High: 20-50%
- Medium: 50-80%
- Low: 80-100%

#### GuardrailsValidator
**Checks:**
1. Perfect correlations (r > 0.99) → Data leakage warning
2. Constant columns → No variance warning
3. Extreme class imbalance (>95%) → Bias alert
4. High duplicate rate (>10%) → Data quality flag
5. Suspiciously round numbers → Possible data fabrication

## Data Flow Sequence

```
1. USER INPUT
   ├─ DataFrame (cleaned from v0.3)
   ├─ AnalysisContext (business goals)
   └─ Optional: v0.1/v0.2/v0.3 outputs

2. CONTEXT PROCESSING
   ├─ Feature prioritization
   ├─ Target identification
   └─ Analysis roadmap creation

3. STATISTICAL ANALYSIS (Parallel)
   ├─ Univariate → Distributions, outliers
   ├─ Bivariate → Correlations, relationships
   ├─ Multivariate → PCA, clustering
   └─ Specialized → Time series, geo, text

4. LLM PROCESSING (if available)
   ├─ Hypothesis generation
   └─ Insight narration

5. POST-PROCESSING
   ├─ Insight prioritization
   └─ Guardrails validation

6. OUTPUT
   └─ Comprehensive JSON report
```

## State Management

```
EDAControllerAgent State:
├─ execution_log: List[str]  # Chronological log
├─ all_results: Dict[str, Any]  # Intermediate results
└─ config: EDAConfig  # Pipeline configuration

Agent/Analyzer State:
├─ name: str  # Identifier
├─ config: Config  # Settings
├─ logger: Logger  # Logging
└─ _state: Dict  # Internal state
```

## Error Handling Strategy

```
┌─────────────────┐
│  Try Analysis   │
└────────┬────────┘
         │
    ┌────▼─────┐
    │ Success? │
    └────┬─────┘
         │
    ┌────▼──────┬──────────┐
    │           │          │
   YES         NO         PARTIAL
    │           │          │
    ▼           ▼          ▼
Continue    Log Error   Continue
            Return      with Warning
            Partial     
            Results     
```

**Principles:**
1. Fail gracefully - never crash the entire pipeline
2. Log warnings for skipped analyses
3. Return partial results when possible
4. Provide fallback for LLM failures

## Extension Points

### Adding a New Analyzer

1. Create file: `analyzers/my_analyzer.py`
2. Inherit from `BaseAnalyzer`
3. Implement `execute()` method
4. Register in `EDAControllerAgent._execute_specialized_analysis()`

### Adding a New Agent

1. Create file: `agents/my_agent.py`
2. Inherit from `BaseAgent`
3. Implement `execute()` method
4. Add to `EDAControllerAgent` orchestration

### Adding LLM Capabilities

1. Add prompt template to `config/llm_config.py`
2. Create method in agent using `llm_client.generate_from_template()`
3. Implement fallback logic for non-LLM mode

## Performance Considerations

**Optimization Strategies:**

1. **Sampling for large datasets:**
   ```python
   if len(data) > config.sample_size_for_plots:
       data_sample = data.sample(config.sample_size_for_plots)
   ```

2. **Lazy evaluation:**
   - Only compute analyses enabled in config
   - Skip expensive operations based on data size

3. **Parallel processing potential:**
   - Univariate, Bivariate, Multivariate can run in parallel
   - Use multiprocessing for independent analyses

4. **Caching:**
   - Cache correlation matrices
   - Reuse profiling results from v0.1

## Security & Privacy

**Data Handling:**
- All processing happens locally
- LLM calls use local Ollama (no cloud)
- No data exfiltration
- Sensitive columns can be excluded via config

**Bias Detection:**
- Class imbalance warnings
- Correlation suspicious pattern detection
- Statistical assumption validation

## Testing Strategy

**Unit Tests:**
- Each analyzer tested independently
- Mock data with known properties
- Edge case coverage (empty, single row, all NaN)

**Integration Tests:**
- Full pipeline with synthetic data
- v0.1-v0.3 integration scenarios
- LLM available/unavailable modes

**Performance Tests:**
- Large dataset handling (1M+ rows)
- Many features (1000+ columns)
- Execution time benchmarks

## Deployment Considerations

**Dependencies:**
- Core: pandas, numpy, scipy, scikit-learn
- Optional: Ollama (for LLM features)
- Minimal external dependencies

**Resource Requirements:**
- Memory: ~2-4GB for typical datasets
- CPU: Multi-core beneficial for parallel analyzers
- Disk: Minimal (outputs JSON + optional plots)

**Scalability:**
- Handles datasets up to millions of rows
- Configurable sampling for visualization
- Streaming processing potential for v0.5
