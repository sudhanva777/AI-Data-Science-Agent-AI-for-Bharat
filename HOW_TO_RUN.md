# How to Run the AI Data Science Employee Project

**Complete Setup and Execution Guide**

---

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [Running the API Server](#running-the-api-server)
- [Running the Dashboard](#running-the-dashboard)
- [Common Workflows](#common-workflows)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start

**TL;DR**: Get up and running in 5 minutes:

```bash
# 1. Clone and navigate
git clone https://github.com/sudhanva777/AI-Data-Science-Employee.git
cd AI-Data-Science-Employee

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start Ollama (in separate terminal)
ollama serve
ollama pull llama3:8b
ollama pull nomic-embed-text

# 5. Run the pipeline
python main_pipeline_integrated.py datasets/netflix_titles.csv --target type

# 6. Start API server (optional)
python api_server.py

# 7. Start dashboard (optional)
streamlit run dashboard/app.py

# 8. Start DataMind UI (Recommended — Full React Control Panel)
cd datamind-ui && npm install && npm run dev
# → http://localhost:5173
```


That's it! Your first ML pipeline is now running.

---

## 🚀 Running v2.0 Production System

**The new v2.0 system is located in `ai_ds_v2/` and offers a production-ready API.**

### 1. Start the v2 API Server
```bash
# Install dependencies if you haven't
pip install -r requirements.txt

# Start the FastAPI server
uvicorn ai_ds_v2.api:app --reload --port 8000
```

### 2. Verify Health
```bash
curl http://localhost:8000/v2/health
```

### 3. Execute a Task (JSON)
```bash
curl -X POST http://localhost:8000/v2/execute \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": "Train a model on datasets/netflix_titles.csv",
    "dataset_path": "datasets/netflix_titles.csv",
    "target_column": "type"
  }'
```

### 4. Run Comprehensive Tests
```bash
python -m pytest tests/test_v2_system.py -v
```


---

## 📋 Prerequisites

### Required Software

| Software | Version | Purpose | Installation |
|----------|---------|---------|--------------|
| **Python** | 3.8+ | Runtime environment | [python.org](https://www.python.org/) |
| **Ollama** | Latest | Local LLM inference | [ollama.ai](https://ollama.ai/) |
| **Git** | Any | Version control | [git-scm.com](https://git-scm.com/) |

### Optional Software

| Software | Version | Purpose | Installation |
|----------|---------|---------|--------------|
| **Docker** | 20.10+ | Containerized deployment | [docker.com](https://www.docker.com/) |
| **Docker Compose** | 1.29+ | Multi-container orchestration | Included with Docker Desktop |

### System Requirements

**Minimum**:
- CPU: 4 cores
- RAM: 8 GB
- Storage: 5 GB free space

**Recommended**:
- CPU: 8+ cores
- RAM: 16 GB
- Storage: 10 GB free space
- GPU: Optional (speeds up training)

---

## 🛠️ Technical Stack

### Storage & Memory
- **Mem0**: Memory management
- **Qdrant**: Local file-based vector database
- **JSON**: Structured report storage
- **Joblib**: Model serialization

### Infrastructure Utilities
- **Run Manager**: `ds_agent_v0_6.utils.run_manager`
  - Use `create_run_dir()` to start a new isolated run
  - Use `get_run_dir()` to access the current run's output folder
- **Context Manager**: `ds_agent_v0_6.utils.context_manager`
  - Use `create_context()` to initialize global state
  - Use `get_context()` to access `target_column`, `run_dir`, etc.

---

## 📥 Installation

### Step 1: Clone Repository

```bash
# Via HTTPS
git clone https://github.com/sudhanva777/AI-Data-Science-Employee.git

# Or via SSH
git clone git@github.com:sudhanva777/AI-Data-Science-Employee.git

# Navigate to directory
cd AI-Data-Science-Employee
```

---

### Step 2: Create Virtual Environment

**On Linux/Mac**:
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows**:
```bash
python -m venv venv
venv\Scripts\activate
```

**Verify activation**:
```bash
which python  # Should show venv/bin/python (Linux/Mac)
where python  # Should show venv\Scripts\python.exe (Windows)
```

---

### Step 3: Install Python Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
pip list | grep pandas
pip list | grep scikit-learn
pip list | grep xgboost
```

**Expected packages**:
- pandas (≥1.3.0)
- numpy (≥1.21.0)
- scikit-learn (≥1.0.0)
- xgboost, lightgbm, catboost
- optuna (≥3.0.0)
- shap (≥0.40.0)
- fastapi, streamlit
- qdrant-client, mem0ai

---

### Step 4: Install and Configure Ollama

#### Install Ollama

**Linux**:
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

**Mac**:
```bash
# Download from https://ollama.ai/download/mac
# Or via Homebrew
brew install ollama
```

**Windows**:
```bash
# Download from https://ollama.ai/download/windows
# Run the installer
```

#### Start Ollama Server

```bash
# Start server (keep this terminal open)
ollama serve
```

**Verify**:
```bash
# In a new terminal
curl http://localhost:11434
# Should return: "Ollama is running"
```

#### Pull Required Models

```bash
# Pull LLM for insights and hypotheses
ollama pull llama3:8b

# Pull embedding model for vector storage
ollama pull nomic-embed-text

# Verify
ollama list
# Should show both models
```

---

### Step 5: Initialize Qdrant (Optional)

Qdrant is automatically initialized on first run. To manually initialize:

```bash
# Create storage directory
mkdir -p qdrant_storage

# No further action needed - auto-initializes on first pipeline run
```

---

## 🏃 Running the Pipeline

### Option 1: Complete Integrated Pipeline (Recommended)

Run all stages (v0.1 → v0.8) in one command:

```bash
# Basic usage
python main_pipeline_integrated.py datasets/your_data.csv --target target_column

# With custom output directory
python main_pipeline_integrated.py datasets/your_data.csv \
    --target target_column \
    --output-dir outputs/my_custom_run

# Disable RL optimization (faster)
python main_pipeline_integrated.py datasets/your_data.csv \
    --target target_column \
    --no-rl

# Use existing v0.5 insights (skip EDA/insights stages)
python main_pipeline_integrated.py datasets/your_data.csv \
    --target target_column \
    --use-existing-v05
```

**Example with Netflix dataset**:
```bash
python main_pipeline_integrated.py datasets/netflix_titles.csv --target type
```

**Expected Output**:
```
[INFO] Starting complete ML pipeline...
[INFO] Loading dataset: datasets/netflix_titles.csv
[INFO] Target variable: type
[INFO] Stage 1/8: Data Profiling... ✓ (2.3s)
[INFO] Stage 2/8: Quality Assessment... ✓ (1.5s)
[INFO] Stage 3/8: Auto Remediation... ✓ (3.2s)
[INFO] Stage 4/8: EDA Analysis... ✓ (12.5s)
[INFO] Stage 5/8: Insight Generation... ✓ (5.8s)
[INFO] Stage 6/8: Feature Engineering... ✓ (8.2s)
[INFO] Stage 7/8: AutoML Training... ✓ (156.3s)
[INFO] Stage 8/8: RL Optimization... ✓ (2.1s)
[INFO] Pipeline completed successfully!
[INFO] Best model: XGBoost
[INFO] Test score: 0.9234
[INFO] Output: outputs/run_20260212_153000/
```

---

### Option 2: Pipeline Router (v1/v2 Co-existence)

Run the pipeline in v1 (legacy) or v2 (supervised) mode:

```python
from pipeline_router import run_pipeline

# v1: Direct AutonomousExecutor
result = run_pipeline("datasets/data.csv", "target", mode="v1")

# v2: IntentParser → ConfidenceValidator → SupervisorRouter
result = run_pipeline("datasets/data.csv", "target", mode="v2")
```

Or via the API:
```bash
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@dataset.csv" -F "target_column=type" -F "mode=v2"
```

v2 does **not** replace v1 — it orchestrates v1 modules through tool wrappers.

---

### Option 3: Individual Stage Execution

Run specific stages for debugging or custom workflows. See [END_TO_END_PIPELINE.md](./END_TO_END_PIPELINE.md) for detailed stage-by-stage instructions.

---

### Option 4: Python API

```python
from main_pipeline_integrated import run_complete_pipeline
import pandas as pd

# Load data
df = pd.read_csv('datasets/your_data.csv')

# Run pipeline
results = run_complete_pipeline(
    df=df,
    target_column='target',
    output_dir='outputs/my_run',
    use_rl=True,
    verbose=True
)

print(f"Best model: {results['best_model_name']}")
print(f"Test score: {results['test_score']:.4f}")
```

---

## 🌐 Running the API Server

### Start Server

```bash
# Start FastAPI server
python api_server.py

# Server runs on http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

**Expected Output**:
```
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

---

### Test API Endpoints

#### Health Check

```bash
curl http://localhost:8000/health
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

#### Single Prediction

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
      "duration": "90 min",
      "listed_in": "Drama, Thriller",
      "description": "A gripping story...",
      "country": "United States",
      "date_added": "January 1, 2020",
      "director": "John Doe",
      "cast": "Actor A, Actor B"
    }
  }'
```

**Response**:
```json
{
  "prediction": "Movie",
  "probability": [0.15, 0.85],
  "model_name": "XGBoost",
  "timestamp": "2026-02-12T15:30:00"
}
```

#### List Available Models

```bash
curl http://localhost:8000/models
```

#### Run Pipeline via API (v1 or v2)

```bash
# v1 mode (legacy)
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@datasets/netflix_titles.csv" \
  -F "target_column=type" \
  -F "mode=v1"

# v2 mode (supervised)
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@datasets/netflix_titles.csv" \
  -F "target_column=type" \
  -F "mode=v2"
```

---

### Interactive API Documentation

Visit http://localhost:8000/docs for:
- Interactive API testing
- Automatic request/response examples
- Request schema validation

---

## 📊 Running the Dashboards

### Option A: Streamlit Dashboard (Legacy)

```bash
streamlit run dashboard/app.py
# → http://localhost:8501
```

Includes v1/v2 mode selector, CSV upload, results browser, and inference page.

---

### Option B: DataMind UI (Recommended — Full React Control Panel)

**Prerequisites**: Node.js 18+

```bash
# Terminal 1: Start Backend API
cd DS_agent
.\venv\Scripts\python.exe -m uvicorn api_server:app --reload --port 8000

# Terminal 2: Start Frontend UI
cd DS_agent/datamind-ui
npm install    # first time only
npm run dev
# → http://localhost:5173
```

**Features**:
- **Dashboard**: System health, recent pipelines, quick stats
- **Pipeline**: Real-time stage progress via SSE streaming
- **Datasets**: Upload CSV, browse schemas, manage data
- **Models**: Registry with metrics, one-click deploy/archive
- **Monitoring**: Drift alerts, latency tracking, prediction rate
- **SQL Analyst**: Execute queries with AI-generated insights
- **AI Assistant**: Streaming multi-agent chat interface

**Architecture**:
- Frontend: React 19, Vite 7, TypeScript, Tailwind CSS v4, Zustand, React Query
- Backend: FastAPI routers at `/api/v1/*` (datasets, models, monitoring, pipelines)

---

### Streamlit Dashboard Features

#### Page 1: 🚀 Run Pipeline

1. **Upload CSV file**
2. **Select target column** from dropdown
3. **Choose execution mode**: v1 (Legacy) or v2 (Supervised)
4. **Configure options**:
   - Enable/disable RL optimization (v1 only)
5. **Click "Run Pipeline"**
6. **Monitor progress** in real-time
7. **View results** when complete

#### Page 2: 📊 View Results

1. **Select a run** from dropdown
2. **View metrics**:
   - Model performance
   - Training time
   - Quality score
3. **Explore plots**:
   - Feature importance
   - Correlation heatmap
   - Distribution plots
4. **Download artifacts**:
   - Model files
   - Metadata JSON
   - Visualizations

#### Page 3: 🎯 Inference

1. **Select a run** to load model bundle
2. **View expected schema** (input format)
3. **Enter raw feature values**
4. **Click "Predict"**
5. **View prediction** and probabilities

---

## 🔄 Common Workflows

### Workflow 1: Quick Experimentation

```bash
# 1. Run pipeline on sample data
python main_pipeline_integrated.py datasets/netflix_titles.csv --target type --no-rl

# 2. Check results
ls -lh outputs/run_*/

# 3. View best model info
cat outputs/run_*/model_metadata.json
```

---

### Workflow 2: Production Model Training

```bash
# 1. Run with RL optimization for better performance
python main_pipeline_integrated.py datasets/production_data.csv \
    --target target_column \
    --output-dir outputs/production_run

# 2. Generate visualizations
python generate_plots.py --run outputs/production_run

# 3. Start API server with best model
python api_server.py

# 4. Test predictions
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @test_input.json
```

---

### Workflow 3: Model Comparison

```bash
# Run 1: Without RL
python main_pipeline_integrated.py data.csv --target col --no-rl --output-dir outputs/baseline

# Run 2: With RL
python main_pipeline_integrated.py data.csv --target col --output-dir outputs/rl_optimized

# Compare results
python -c "
import json
with open('outputs/baseline/run_metadata.json') as f:
    baseline = json.load(f)
with open('outputs/rl_optimized/run_metadata.json') as f:
    rl = json.load(f)
    
print(f'Baseline: {baseline[\"test_score\"]:.4f}')
print(f'RL: {rl[\"test_score\"]:.4f}')
print(f'Improvement: {(rl[\"test_score\"] - baseline[\"test_score\"]):.4f}')
"
```

---

### Workflow 4: Dashboard-Driven Development

```bash
# Option A: Streamlit dashboard
streamlit run dashboard/app.py

# Option B: DataMind UI (recommended)
cd datamind-ui && npm run dev

# Upload datasets and experiment via UI
# Choose v1 or v2 execution mode
# Compare runs visually
# Test predictions interactively
```

---

### Workflow 5: v1 + v2 Co-existence Testing

```bash
# 1. Start API server
python api_server.py

# 2. Run same dataset through v1
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@data.csv" -F "target_column=target" -F "mode=v1"

# 3. Run same dataset through v2
curl -X POST http://localhost:8000/run-pipeline \
  -F "file=@data.csv" -F "target_column=target" -F "mode=v2"

# 4. Compare outputs
# v2 result includes: plan_id, task_type, telemetry, agent trace
```

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root:

```bash
# Ollama settings
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3:8b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

# Qdrant settings
QDRANT_PATH=./qdrant_storage
QDRANT_COLLECTION=ml_runs

# MLflow settings (optional)
MLFLOW_TRACKING_URI=./mlruns

# API settings
API_HOST=0.0.0.0
API_PORT=8000

# Dashboard settings
DASHBOARD_PORT=8501
```

---

### Pipeline Configuration

Edit `main_pipeline_integrated.py` to customize:

```python
# Optuna settings
N_OPTUNA_TRIALS = 50  # Number of hyperparameter trials

# Feature engineering
TEXT_FEATURES_MAX = 50  # TF-IDF max features
MAX_ONE_HOT_CARDINALITY = 10  # One-hot encoding threshold

# RL settings
USE_RL_BY_DEFAULT = True  # Enable RL optimization
RL_EXPLORATION_FACTOR = 1.0  # UCB exploration constant

# Output settings
DEFAULT_OUTPUT_DIR = 'outputs'
SAVE_PLOTS = True
GENERATE_SHAP = True
```

---

## 🛠 Troubleshooting

### Issue 1: Ollama Connection Error

**Symptom**:
```
ConnectionError: Cannot connect to Ollama server
```

**Solution**:
```bash
# 1. Check if Ollama is running
curl http://localhost:11434

# 2. If not running, start it
ollama serve

# 3. Verify models are pulled
ollama list

# 4. Pull missing models
ollama pull llama3:8b
ollama pull nomic-embed-text
```

---

### Issue 2: Module Import Errors

**Symptom**:
```
ModuleNotFoundError: No module named 'ds_agent_v0_7'
```

**Solution**:
```bash
# 1. Ensure you're in the project root
pwd  # Should show .../AI-Data-Science-Employee

# 2. Ensure virtual environment is activated
which python  # Should show venv/bin/python

# 3. Reinstall dependencies
pip install -r requirements.txt

# 4. Add project to PYTHONPATH (if needed)
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

**On Windows**:
```bash
set PYTHONPATH=%PYTHONPATH%;%CD%
```

---

### Issue 3: Out of Memory

**Symptom**:
```
MemoryError: Unable to allocate array
```

**Solution**:
```bash
# Reduce memory usage by:

# 1. Disable Optuna tuning
python main_pipeline_integrated.py data.csv --target col --no-optuna

# 2. Reduce TF-IDF features (edit code)
TEXT_FEATURES_MAX = 20  # Instead of 50

# 3. Use sampling for large datasets
df_sample = df.sample(n=10000, random_state=42)
```

---

### Issue 4: API Server Port Conflict

**Symptom**:
```
OSError: [Errno 48] Address already in use
```

**Solution**:
```bash
# 1. Find process using port 8000
lsof -i :8000  # Linux/Mac
netstat -ano | findstr :8000  # Windows

# 2. Kill process
kill -9 <PID>  # Linux/Mac
taskkill /PID <PID> /F  # Windows

# 3. Or use different port
uvicorn api_server:app --port 8001
```

---

### Issue 5: Dashboard Won't Start

**Symptom**:
```
streamlit: command not found
```

**Solution**:
```bash
# 1. Reinstall streamlit
pip install streamlit

# 2. Verify installation
streamlit --version

# 3. Run with full path (if needed)
python -m streamlit run dashboard/app.py
```

---

### Issue 6: Training Too Slow

**Solutions**:

1. **Reduce Optuna trials**:
```python
trainer = TwoStageTrainer(n_optuna_trials=20)  # Instead of 50
```

2. **Disable RL**:
```bash
python main_pipeline_integrated.py data.csv --target col --no-rl
```

3. **Use fewer models**:
```python
pool = ModelPoolManager(models_to_include=['XGBoost', 'LightGBM'])
```

4. **Sample large datasets**:
```python
df_sample = df.sample(frac=0.5, random_state=42)
```

---

## 🐳 Docker Deployment (Advanced)

### Build and Run with Docker

```bash
# Build image
docker build -t ai-ds-employee .

# Run container
docker run -p 8000:8000 -p 8501:8501 ai-ds-employee
```

### Docker Compose

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

**Services**:
- API: http://localhost:8000
- Dashboard: http://localhost:8501
- MLflow: http://localhost:5000

---

## 📚 Additional Resources

### Documentation

- **[README.md](./README.md)**: Project overview and features
- **[END_TO_END_PIPELINE.md](./END_TO_END_PIPELINE.md)**: Complete pipeline guide
- **Version-specific READMEs**:
  - [ds_agent_v0_4/README.md](./ds_agent_v0_4/README.md): EDA Agent
  - [ds_agent_v0_6/README.md](./ds_agent_v0_6/README.md): Feature Engineering
  - [ds_agent_v0_7/README.md](./ds_agent_v0_7/README.md): AutoML Core
  - [ds_agent_v0_8/README.md](./ds_agent_v0_8/README.md): RL Optimization

### External Resources

- **[Ollama Documentation](https://github.com/ollama/ollama/blob/main/docs/readme.md)**: LLM setup
- **[Optuna Documentation](https://optuna.readthedocs.io/)**: Hyperparameter tuning
- **[FastAPI Documentation](https://fastapi.tiangolo.com/)**: API development
- **[Streamlit Documentation](https://docs.streamlit.io/)**: Dashboard development

---

## 🎯 Next Steps

After completing setup:

1. ✅ **Run your first pipeline**:
   ```bash
   python main_pipeline_integrated.py datasets/netflix_titles.csv --target type
   ```

2. ✅ **Start the API server**:
   ```bash
   python api_server.py
   ```

3. ✅ **Launch the dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

4. ✅ **Experiment with your own data**:
   - Place CSV in `datasets/`
   - Run pipeline with your target column
   - Explore results in dashboard

---

**Setup Status**: Complete ✅

You're now ready to use the AI Data Science Employee for production-grade AutoML!

Need help? Check the [Troubleshooting](#troubleshooting) section or open an issue on GitHub.
