# AI Data Science Employee

**End-to-End AutoML Pipeline with Reinforcement Learning**

[![Version](https://img.shields.io/badge/version-1.0-blue.svg)]()
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)]()
[![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)]()

---

## What This Project Does

An **automated machine learning pipeline** that takes raw CSV data and produces a trained, evaluated model — with a single command. The system handles:

- ✅ Data quality assessment and scoring
- ✅ Automated data cleaning
- ✅ Exploratory data analysis (EDA)
- ✅ Insight generation (LLM-powered)
- ✅ Feature engineering
- ✅ Model training with hyperparameter tuning
- ✅ Model evaluation and selection
- ✅ RL-based optimization for model selection

---

## Pipeline Architecture

```
Raw CSV Data
     ↓
[v0.1] Data Profiling      → Dataset understanding
[v0.2] Quality Gatekeeper  → Issue detection & scoring  
[v0.3] Auto Remediation    → Safe automated cleaning
[v0.4] EDA Agent           → Statistical analysis
[v0.5] Insights Agent      → LLM-powered recommendations
[v0.6] Feature Engineering → Smart feature creation
[v0.7] AutoML Core         → Model training & tuning
[v0.8] RL Optimization     → Self-improving model selection
     ↓
Trained Model + Evaluation Report
```

---

## Quick Start

### Installation

```bash
# Clone and setup
git clone https://github.com/sudhanva777/AI-Data-Science-Employee.git
cd AI-Data-Science-Employee

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline (One Command)

```bash
python main_pipeline_integrated.py datasets/your_data.csv --target target_column
```

**Example:**
```bash
python main_pipeline_integrated.py datasets/netflix_titles.csv --target type
```

---

## Outputs Produced

After running the pipeline, you'll find in `outputs/`:

| File | Description |
|------|-------------|
| `best_model.pkl` | Trained model (joblib format) |
| `evaluation_report.json` | Metrics, run ID, timestamp |
| `feature_creation_log.json` | Features created by v0.6 |
| `feature_selection_log.json` | Features selected |
| `experience.db` | Meta-learning database |

---

## Generate Visualizations

```bash
python generate_plots.py --data datasets/your_data.csv --target target_column
```

Creates 4 presentation-ready plots in `plots/`:
1. Target distribution
2. Feature correlations
3. Model performance summary
4. Feature engineering breakdown

---

## Project Structure

```
DS_agent/
├── main_pipeline_integrated.py   # Main entry point
├── generate_plots.py             # Visualization generator
├── datasets/                     # Input datasets
├── outputs/                      # Pipeline outputs
├── ds_agent_v0_1/               # Data Profiler
├── ds_agent_v0_2/               # Quality Gatekeeper
├── ds_agent_v0.3/               # Auto Remediation
├── ds_agent_v0_4/               # EDA Agent
├── ds_agent_v0_5/               # Insights Agent
├── ds_agent_v0_6/               # Feature Engineering
├── ds_agent_v0_7/               # AutoML Core
└── ds_agent_v0_8/               # RL Optimization
```

---

## Technical Stack

- **ML**: scikit-learn, XGBoost, LightGBM, CatBoost
- **AutoML**: Optuna (hyperparameter tuning)
- **Explainability**: SHAP
- **LLM**: Ollama (local Llama3)
- **RL**: Q-Learning, Contextual Bandits
- **Tracking**: MLflow

---

## Author

**Sudhanva Patil**  
AI/ML Engineer  

---

## License

MIT License
