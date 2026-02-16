# Changelog

All notable changes to the AI Data Science Employee project.

## [v2.5] - 2026-02-17

### Added — Premium React Dashboard (`dashboard-ui/`)
- **New Frontend Architecture**: Built with React 18, Vite, Tailwind CSS v4, and Zustand.
- **SaaS Design System**: Complete UI overhaul — white minimalist theme, professional typography (Inter/JetBrains Mono), and semantic status colors.
- **Components**:
  - `TopBar` with live health telemetry (polls `/health`).
  - `Sidebar` with navigation and active route highlighting.
  - `RunPipeline` page with drag-and-drop CSV upload and **v1/v2 mode toggle**.
  - `ExecutionDetail` with 4 interactive charts (Feature Importance, Model Comparison, Distributions, Radar Metrics).
  - `Models` library to browse and download artifacts.
- **Routing**: Client-side routing via `react-router-dom` (SPA).
- **State Management**: Global execution state with localStorage persistence.

### Changed — Documentation
- **Updated READMEs**: Root `README.md` and `dashboard-ui/README.md` reflect the new stack.
- **Updated HOW_TO_RUN**: Comprehensive guide now includes React dashboard setup.

### Guaranteed
- **Zero breaking changes** to backend API (frontend consumes existing endpoints).

## [v2.0 System] - 2026-02-16

### Added — Production Architecture (`ai_ds_v2/`)
- **Pydantic schemas** (`schemas/`): `TaskIntent`, `ExecutionPlan`, `ExecutionState`, `AgentOutput`, `TelemetrySnapshot`, `ClarificationRequest`
- **Typed config system** (`config.py` + YAML): Agent timeouts, orchestration limits, LLM settings
- **BaseAgent** with `TimeoutGuard`: Thread-based timeout enforcement (Windows-compatible)
- **TelemetryManager**: Per-agent execution metrics, snapshots, routing logs
- **StateManager**: JSON checkpoint persistence with resume capability
- **AuditLogger**: Structured JSON audit logging
- **IntentParser**: LLM + rule-based intent parsing with confidence scoring
- **ConfidenceValidator**: Intent threshold (0.75) + dataset quality checks
- **WorkflowPlanner**: Deterministic workflow templates (automl, eda, data_quality, sql_query)
- **SupervisorRouter**: Step limiter (50), exponential retry backoff (2^n), telemetry integration
- **8 Tools**: DataLoader, Profiler, EDA, AutoML, SQL Parse/Execute, Visualization, MLflow
- **4 Agents**: DataQuality, EDA, AutoML, SQL — all extending BaseAgent
- **FastAPI v2 API** (`api.py`): `/v2/execute`, `/v2/plan`, `/v2/health`, `/v2/telemetry`
- **PrometheusIntegration**: Metric export hooks (graceful fallback)
- **33 unit tests** all passing (`tests/test_v2_system.py`)

## [v2.4] - 2026-02-16

### Added — Production Safeguards
- **TelemetryManager** (`telemetry_manager.py`): Per-agent execution metrics, snapshots, routing logs
- **Timeout Guards** (`TimeoutGuard`): Thread-based per-agent timeout enforcement (Windows-compatible)
- **Step Limiter**: `MAX_EXECUTION_STEPS = 50` prevents infinite loops
- **Confidence Validator** (`confidence_validator.py`): Pre-flight data quality scoring (threshold 0.75)
- **Test suite** (`test_production_safeguards.py`): 21 tests covering all safeguards

### Changed
- Upgraded `autonomous_executor.py` from v2.3 to v2.4
- Enhanced `_run_safe()` with timeout guard + telemetry recording
- Enhanced `execute()` with confidence validation + step counter
- Final report now includes telemetry snapshot and confidence score
- Agent timeout configuration: Profiler 300s, Cleaner 300s, FeatureEng 900s, AutoML 3600s

### Guaranteed
- **Zero breaking changes** — fully backward compatible

---

## [v2.3] - 2026-02-16

### Added - Safety Contract Enforcement
- **SafetyValidator module** (`safety_validator.py`): Validates all agent outputs against 8 critical safety rules
- **Output validation** in Supervisor's `_run_safe` wrapper: Automatic enforcement with fallback handling
- **Prompt templates** for LLM agents with embedded Safety Contract:
  - `prompts/safety_contract.txt` - Canonical contract text
  - `prompts/insight_agent_prompt.txt` - Insight generation template
  - `prompts/eda_agent_prompt.txt` - EDA analysis template
- **PromptTemplateLoader utility** for dynamic prompt management
- **Test suite** (`test_safety_contract.py`) with 9 comprehensive test cases

### Changed
- Upgraded `autonomous_executor.py` from v2.2 to v2.3
- Enhanced `_run_safe` method to validate outputs and apply safe fallbacks
- Updated class docstring to reflect Safety Contract enforcement

### Guaranteed
- **Zero breaking changes** to existing dashboard and API functionality
- Backward compatible with all existing pipelines

---

## [v2.2] - 2026-02-16

### Added - Global Schema & Stage Readiness
- **Stage Readiness Logic**: Supervisor now skips unnecessary steps (e.g., cleaning clean data)
- **Global Schema Standard**: All outputs follow strict JSON schema with required keys
- **Flat execution state**: `profiling_done`, `cleaning_done`, etc. flags

### Changed
- Refactored state dictionary from nested to flat structure
- Enhanced `decide_next_step` with readiness checks

---

## [v2.1] - 2026-02-16

### Added - State Machine Supervisor
- **State persistence**: `execution_state.json` for resume capability
- **Dynamic Decision Engine**: `decide_next_step()` method for autonomous agent selection
- **Fault-tolerant wrapper**: `_run_safe()` with retry logic
- **Execution loop**: Event-driven pipeline execution

### Changed
- Replaced linear execution flow with state-machine pattern
- Added `_load_state()` and `_save_state()` methods

---

## [v2.0 and earlier]
See individual component READMEs for historical changes.
