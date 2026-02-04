# v0.4 - Human-like Automated EDA Agent

## 🎯 Overview

The v0.4 EDA Agent is a modular, production-grade exploratory data analysis system that mimics the workflow of an experienced data scientist. It integrates seamlessly with the existing AI Data Science Employee pipeline (v0.1-v0.3) and uses local LLMs for intelligent insight generation.

## 🏗️ Architecture

### Core Components

```
v0.4 EDA Agent
├── EDAControllerAgent (Orchestrator)
├── Agents (Intelligence Layer)
│   ├── ContextAgent          - Business context processing
│   ├── ProfilingSummaryAgent - v0.1-v0.3 integration
│   ├── HypothesisGenerator   - LLM-powered hypothesis creation
│   ├── InsightNarrator       - Statistical → Natural language
│   └── InsightPrioritizer    - Importance ranking
├── Analyzers (Statistical Layer)
│   ├── UnivariateAnalyzer    - Single variable analysis
│   ├── BivariateAnalyzer     - Pairwise relationships
│   ├── MultivariateAnalyzer  - PCA, clustering
│   └── Specialized/
│       ├── TimeSeriesAnalyzer - Temporal patterns
│       ├── GeoAnalyzer       - Geographic (stub)
│       └── TextAnalyzer      - NLP (stub)
├── Validators
│   └── GuardrailsValidator   - Sanity checks, bias detection
└── Utils
    ├── LLMClient             - Ollama integration
    ├── PlottingUtils         - Visualization (stub)
    └── StatisticalUtils      - Helper functions (stub)
```

### Data Flow

```
1. Input: Cleaned DataFrame + Context + v0.1-v0.3 outputs
         ↓
2. ContextAgent: Process business context, prioritize features
         ↓
3. ProfilingSummaryAgent: Integrate previous module outputs
         ↓
4. Statistical Analyzers (parallel):
   - UnivariateAnalyzer
   - BivariateAnalyzer
   - MultivariateAnalyzer
   - TimeSeriesAnalyzer (if applicable)
         ↓
5. HypothesisGenerator: LLM-generated hypotheses
         ↓
6. InsightNarrator: Convert stats to narratives (LLM)
         ↓
7. InsightPrioritizer: Rank by business value
         ↓
8. GuardrailsValidator: Final sanity checks
         ↓
9. Output: Comprehensive EDA Report (JSON)
```

## 📦 Installation

```bash
# Navigate to project root
cd ai_ds_employee

# Install dependencies
pip install -r requirements.txt

# Optional: Install Ollama for LLM features
# Download from https://ollama.ai
# Then pull a model:
ollama pull llama3.2
```

## 🚀 Quick Start

> [!TIP]
> **Unified Pipeline (Recommended)**: For the easiest experience, run `python pipeline_runner.py` from the project root. This automatically handles quality checks, cleaning, and EDA.

### Standalone Usage

```python
from modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext
import pandas as pd

# 1. Load your data (from v0.3 Auto Cleaner)
df = pd.read_csv("cleaned_data.csv")

# 2. Define business context
context = AnalysisContext(
    domain="finance",
    project_goal="predict customer churn",
    target_variable="churned",
    kpis=["churned", "revenue", "tenure"],
    feature_priorities=["engagement_score", "support_tickets"],
    time_column="signup_date"
)

# 3. Configure EDA
config = EDAConfig(
    analysis_depth="comprehensive",
    generate_hypotheses=True,
    generate_narratives=True,
    enable_clustering=True,
    output_dir="./eda_results"
)

# 4. Run EDA
controller = EDAControllerAgent(config=config)
report = controller.execute(
    data=df,
    context=context,
    v01_profile=v01_output,  # Optional: from Data Profiler
    v02_quality=v02_output,  # Optional: from Quality Gatekeeper
    v03_cleaned_meta=v03_meta  # Optional: from Auto Cleaner
)

# 5. Access results
print(f"Found {len(report['insights'])} insights")
print(f"Generated {len(report['hypotheses'])} hypotheses")
```

## 🔧 Configuration

### EDAConfig Options

```python
EDAConfig(
    # Analysis depth
    analysis_depth="comprehensive",  # "quick" | "standard" | "comprehensive"
    
    # Statistical thresholds
    correlation_threshold=0.7,
    outlier_std_threshold=3.0,
    missing_threshold=0.3,
    
    # Enable/disable analyses
    enable_univariate=True,
    enable_bivariate=True,
    enable_multivariate=True,
    enable_clustering=True,
    enable_pca=True,
    
    # LLM features
    generate_hypotheses=True,
    generate_narratives=True,
    
    # Output
    save_plots=True,
    output_dir="./eda_outputs"
)
```

### AnalysisContext Options

```python
AnalysisContext(
    domain="retail",  # Business domain
    project_goal="optimize pricing strategy",
    target_variable="revenue",
    kpis=["revenue", "conversion_rate", "cart_size"],
    feature_priorities=["price", "discount", "category"],
    time_column="transaction_date",
    business_rules={"min_price": 0, "max_discount": 0.5},
    expected_relationships={"revenue": ["price", "quantity"]},
    stakeholder_questions=["What drives revenue?", "Are there seasonal patterns?"]
)
```

## 🧪 Running the Example

```bash
# Run the comprehensive demo
cd ai_ds_employee
python examples/run_eda_pipeline.py
```

This will:
1. Generate a synthetic customer churn dataset
2. Run the complete EDA pipeline
3. Display insights, hypotheses, and warnings
4. Save a detailed JSON report

## 📊 Output Format

The EDA report is a structured JSON file containing:

```json
{
  "metadata": {
    "version": "0.4",
    "timestamp": "2024-01-15T10:30:00",
    "execution_time_seconds": 12.5
  },
  "context": { /* Business context and feature priorities */ },
  "profile_summary": { /* Dataset overview and integration */ },
  "analyses": {
    "univariate": { /* Distribution analysis */ },
    "bivariate": { /* Correlations and relationships */ },
    "multivariate": { /* PCA, clustering */ },
    "specialized": { /* Time series, geo, etc. */ }
  },
  "hypotheses": [ /* LLM-generated hypotheses */ ],
  "insights": [ /* Prioritized narrative insights */ ],
  "warnings": [ /* Data quality and bias alerts */ ]
}
```

## 🤖 LLM Integration

### Using Ollama (Recommended)

```bash
# Install Ollama
# Visit https://ollama.ai for installation

# Pull a model
ollama pull llama3.2  # Fast, 3B params
# OR
ollama pull llama3.1  # More capable, 8B params

# The EDA agent will automatically detect and use Ollama
```

### LLM Features

1. **Hypothesis Generation**: Proposes testable hypotheses based on findings
2. **Insight Narration**: Converts statistical results to business language
3. **Anomaly Explanation**: Suggests reasons for detected anomalies

### Fallback Mode

If Ollama is not available:
- The pipeline continues with rule-based alternatives
- Statistical analysis remains fully functional
- Hypotheses and narratives use template-based generation
- A warning is logged: "LLM not available - using fallback"

## 🔌 Integration with v0.1-v0.3

### v0.1 Data Profiler Integration

```python
# Pass profiler output to EDA
v01_profile = {
    "dataset_name": "customers",
    "schema": df.dtypes.to_dict(),
    "n_rows": len(df)
}

report = controller.execute(data=df, v01_profile=v01_profile, ...)
```

### v0.2 Quality Gatekeeper Integration

```python
# Pass quality assessment
v02_quality = {
    "quality_score": 0.95,
    "quality_flags": ["5% missing in income"],
    "validation_passed": True
}

report = controller.execute(data=df, v02_quality=v02_quality, ...)
```

### v0.3 Auto Cleaner Integration

```python
# Pass cleaning metadata
v03_meta = {
    "transformations_applied": ["Imputed income", "Removed duplicates"],
    "rows_removed": 42
}

report = controller.execute(data=df, v03_cleaned_meta=v03_meta, ...)
```

## 🎨 Key Features

### 1. Context-Aware Analysis
- Prioritizes features based on business goals
- Focuses on target variable relationships
- Considers domain-specific patterns

### 2. Comprehensive Statistical Analysis
- **Univariate**: Distributions, outliers, skewness
- **Bivariate**: Correlations, ANOVA, chi-square tests
- **Multivariate**: PCA, K-means clustering
- **Specialized**: Time series, geographic (extensible)

### 3. Intelligent Insights
- LLM-generated natural language explanations
- Priority ranking by business value
- Actionable recommendations

### 4. Data Quality Guardrails
- Detects data leakage (perfect correlations)
- Identifies class imbalance
- Flags suspicious patterns
- Bias detection

### 5. Modular Design
- Easy to extend with new analyzers
- Swappable LLM backends
- Clean separation of concerns
- Production-ready error handling

## 📈 Advanced Usage

### Custom Analyzer

```python
from modules.v0_4_eda_agent.analyzers.base_analyzer import BaseAnalyzer

class MyCustomAnalyzer(BaseAnalyzer):
    def __init__(self, config):
        super().__init__(name="MyAnalyzer", config=config)
    
    def execute(self, data, context):
        # Your analysis logic
        results = {"custom_metric": 42}
        insights = ["Custom insight"]
        
        return AnalysisResult(
            analyzer_name=self.name,
            analysis_type="custom",
            results=results,
            insights=insights
        )

# Register with controller
controller.custom_analyzer = MyCustomAnalyzer(config)
```

### Custom LLM Backend

```python
from modules.v0_4_eda_agent.utils.llm_client import get_llm_client
from modules.v0_4_eda_agent.config.llm_config import LLMConfig

# Configure for different model
config = LLMConfig(
    model_name="mistral",
    temperature=0.5,
    max_tokens=2000
)

llm = get_llm_client(config)
```

## 🛣️ Roadmap

### Current (v0.4)
- ✅ Modular architecture
- ✅ Univariate, bivariate, multivariate analysis
- ✅ LLM integration (Ollama)
- ✅ Context-aware prioritization
- ✅ Guardrails validation

### Planned (v0.4.1)
- ⏳ Complete time series analysis
- ⏳ Geographic analysis
- ⏳ Text/NLP analysis
- ⏳ Interactive visualizations
- ⏳ HTML report generation

### Future (v0.5+)
- 📋 Automated feature engineering
- 📋 Integration with AutoML (v0.6)
- 📋 A/B test analysis
- 📋 Causal inference tools

## 🐛 Troubleshooting

### "LLM not available" warning
- Install Ollama: https://ollama.ai
- Pull a model: `ollama pull llama3.2`
- Verify server: `curl http://localhost:11434/api/tags`

### Clustering fails
- Requires at least 2 numeric features
- Needs at least 10 complete samples
- Check for NaN values

### Time series analysis skipped
- Specify `time_column` in AnalysisContext
- Ensure column contains datetime values
- Check for valid date parsing

## 📝 Contributing

To extend the EDA agent:

1. Create new analyzer in `analyzers/` or `analyzers/specialized/`
2. Inherit from `BaseAnalyzer`
3. Implement `execute()` method
4. Return `AnalysisResult` object
5. Register in `EDAControllerAgent`

## 📄 License

Part of the AI Data Science Employee project.

## 🤝 Acknowledgments

- Built with pandas, scikit-learn, scipy
- LLM integration via Ollama
- Inspired by human data science workflows
