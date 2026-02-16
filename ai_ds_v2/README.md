# AI Data Science Employee v2.0 (Production System)

**Enterprise-grade autonomous data science platform with strict safety guards, determinism, and observability.**

This package (`ai_ds_v2/`) contains the re-architected production system, built from the ground up to address the limitations of v1.0.

## 🌟 Key Features

### 1. Production Safeguards
- **Timeout Guards**: Thread-based timeout enforcement per user/agent (Windows-compatible).
- **Step Limiter**: Hard limit of 50 steps per workflow to prevent infinite loops.
- **Confidence Validation**: LLM intent classification with confidence scores. Blocks execution if confidence < 0.75 or dataset quality is poor.
- **Retry Backoff**: Exponential backoff (2^n) for transient failures.

### 2. Observable Architecture
- **TelemetryManager**: records every agent execution (time, success, memory) and aggregates snapshots.
- **AuditLogger**: Structured JSON logs for compliance and post-mortem debugging.
- **Prometheus Hooks**: Ready for metric export to Grafana/Prometheus.

### 3. Type-Safe Contracts
- **Pydantic Schemas**: strict strict input/output validation for all components.
- **Config System**: Typed `config.py` with YAML loading for timeouts and limits.

## 📦 Package Structure

```
ai_ds_v2/
├── agents/             # Concrete agents extending BaseAgent
│   ├── base_agent.py   # Abstract base with TimeoutGuard
│   ├── automl_agent.py
│   ├── eda_agent.py
│   └── ...
├── infrastructure/     # Core plumbing
│   ├── telemetry_manager.py
│   ├── state_manager.py
│   └── audit_logger.py
├── orchestration/      # Brain of the system
│   ├── intent_parser.py
│   ├── confidence_validator.py
│   ├── workflow_planner.py
│   └── supervisor_router.py
├── schemas/            # Pydantic data models
│   ├── task_intent.py
│   └── execution_plan.py
├── tools/              # Wrappers around v1.0 logic
│   └── ...
└── api.py              # FastAPI v2 endpoint
```

## 🚀 Usage

### REST API

Start the server:
```bash
uvicorn ai_ds_v2.api:app --reload
```

**Endpoints**:
- `POST /v2/execute`: Run a natural language task
- `POST /v2/plan`: Get execution plan without running
- `GET /v2/telemetry`: View system metrics

**Example Request**:
```json
POST /v2/execute
{
  "user_input": "Train a model to predict price on houses.csv",
  "dataset_path": "data/houses.csv"
}
```

### Python API

```python
from ai_ds_v2.config import load_config
from ai_ds_v2.orchestration.supervisor_router import SupervisorRouter
# ... see tests/test_v2_system.py for full example
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
python -m pytest tests/test_v2_system.py -v
```
