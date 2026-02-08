# v0.5 Insights & Recommendation Agent

> [!NOTE]
> **Part of the Unified Pipeline**: This module integrates with `pipeline_runner.py`. Run `python pipeline_runner.py --run_v05` for the complete experience.

## 🎯 Overview

The v0.5 Insights Agent provides **hybrid rule-based + LLM-powered insight generation** with confidence scoring, severity classification, and actionable recommendations. It uses **100% local execution** via Ollama - no cloud costs.

## 🏗️ Architecture

```
Input: Cleaned DataFrame + EDA Summary (from v0.4)
          ↓
┌─────────────────────────────────────┐
│  v0.5 Insights Agent                │
│  ┌─────────────┐   ┌─────────────┐  │
│  │ Rule Engine │ ↔ │ Ollama LLM  │  │
│  └─────────────┘   └─────────────┘  │
│           ↓               ↓         │
│  ┌──────────────────────────────┐   │
│  │    Insight Synthesizer       │   │
│  └──────────────────────────────┘   │
└────────────────┬────────────────────┘
                 ↓
Output: insights_v05.json
```

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Hybrid Intelligence** | Rule-based statistics + LLM reasoning |
| **Confidence Scoring** | 0.0 - 1.0 for each insight |
| **Severity Classification** | low / medium / high / critical |
| **Actionable Recommendations** | With estimated impact and timeline |
| **PII Detection** | Automatic masking before LLM calls |
| **Fallback Chain** | Ollama → Rules → Minimal fallback |
| **Cost** | **$0.00** - 100% local execution |

## 🚀 Quick Start

```python
from ds_agent_v0_5 import InsightsAgentV5
import pandas as pd

# Load data
df = pd.read_csv("cleaned_data.csv")

# Generate insights
agent = InsightsAgentV5()
report = agent.generate_insights(df)

# Access results
print(f"Generated {len(report.insights)} insights")
for insight in report.insights:
    print(f"[{insight.severity}] {insight.text}")
```

## ⚙️ Configuration

Edit `llm_config.yaml`:

```yaml
ollama:
  model: llama3.1:8b    # Primary model
  temperature: 0.3
  timeout: 30

processing:
  enable_llm: true      # Set false for rule-only mode
  enable_pii_detection: true
```

## 📊 Output Format

```json
{
  "metadata": {
    "pipeline_version": "v0.5",
    "processing_mode": "hybrid",
    "llm_used": true,
    "cost_usd": 0.0
  },
  "insights": [
    {
      "id": "corr_abc123",
      "text": "High correlation detected between X and Y",
      "source": "X, Y",
      "severity": "high",
      "confidence": 0.92
    }
  ],
  "recommendations": [
    {
      "action": "Review correlated features",
      "priority": "high",
      "estimated_impact": "Reduce multicollinearity",
      "timeline": "1-2 days"
    }
  ]
}
```

## 🧪 Testing

```bash
cd ds_agent_v0_5
pytest tests/ -v
```

## 📦 Requirements

- Python 3.10+
- Ollama with `llama3.1:8b` model
- pandas, numpy, pyyaml, requests
