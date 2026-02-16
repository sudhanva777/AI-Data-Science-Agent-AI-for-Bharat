"""
AI Data Science Employee v2.0 — FastAPI Application.

Endpoints:
- POST /v2/execute — Execute a natural language data science task
- POST /v2/plan — Get execution plan without running
- GET  /v2/health — Health check
- GET  /v2/telemetry — Current telemetry snapshot
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ai_ds_v2.config import load_config, V2Config
from ai_ds_v2.orchestration.intent_parser import IntentParser
from ai_ds_v2.orchestration.confidence_validator import ConfidenceValidator
from ai_ds_v2.orchestration.workflow_planner import WorkflowPlanner
from ai_ds_v2.orchestration.supervisor_router import SupervisorRouter
from ai_ds_v2.infrastructure.telemetry_manager import TelemetryManager
from ai_ds_v2.infrastructure.state_manager import StateManager
from ai_ds_v2.infrastructure.audit_logger import AuditLogger
from ai_ds_v2.agents.data_quality_agent import DataQualityAgent
from ai_ds_v2.agents.eda_agent import EDAAgent
from ai_ds_v2.agents.automl_agent import AutoMLAgent
from ai_ds_v2.agents.sql_agent import SQLAgent


# ─── Pydantic request/response models ───────────────────────
class TaskRequest(BaseModel):
    """User request to execute a data science task."""
    user_input: str = Field(description="Natural language task description")
    dataset_path: Optional[str] = None
    target_column: Optional[str] = None


class PlanResponse(BaseModel):
    plan_id: str
    task_type: str
    steps: list
    confidence: float


# ─── Application Setup ──────────────────────────────────────
app = FastAPI(
    title="AI Data Science Employee v2.0",
    description="Production-grade autonomous data science system",
    version="2.0.0",
)

# Load config
config = load_config()

# Initialize infrastructure
telemetry = TelemetryManager()
state_manager = StateManager(checkpoint_dir="./v2_checkpoints")
audit_logger = AuditLogger(log_dir="./v2_audit_logs", run_id="api")

# Initialize agents
agents = {
    "data_quality": DataQualityAgent(config={"timeout": config.get_agent_timeout("data_quality")}),
    "eda": EDAAgent(config={"timeout": config.get_agent_timeout("eda")}),
    "automl": AutoMLAgent(config={"timeout": config.get_agent_timeout("automl")}),
    "sql": SQLAgent(config={"timeout": config.get_agent_timeout("sql")}),
}

# Initialize orchestration
intent_parser = IntentParser(llm_config={"model": config.llm.model})
confidence_validator = ConfidenceValidator()
workflow_planner = WorkflowPlanner(config=config)
supervisor = SupervisorRouter(
    agents=agents,
    config=config,
    telemetry=telemetry,
    state_manager=state_manager,
    audit_logger=audit_logger,
)


# ─── Endpoints ───────────────────────────────────────────────
@app.get("/v2/health")
async def health():
    """Health check."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "agents": list(agents.keys()),
        "config": {
            "max_execution_steps": config.orchestration.max_execution_steps,
            "confidence_threshold": config.orchestration.confidence_threshold,
        },
    }


@app.post("/v2/plan")
async def get_plan(request: TaskRequest):
    """Parse intent and return execution plan without executing."""
    # Parse intent
    intent = intent_parser.parse(request.user_input)

    # Override with explicit params if provided
    if request.dataset_path:
        intent.dataset_path = request.dataset_path
    if request.target_column:
        intent.target_column = request.target_column

    # Validate confidence
    if not confidence_validator.validate_intent(intent):
        clarification = confidence_validator.generate_clarification(
            intent, request.user_input
        )
        return {
            "status": "clarification_needed",
            "confidence": clarification.confidence,
            "questions": clarification.questions,
            "suggested_intent": clarification.suggested_intent.model_dump(),
        }

    # Create plan
    plan = workflow_planner.plan(intent)

    return PlanResponse(
        plan_id=plan.plan_id,
        task_type=plan.task_type,
        steps=[s.model_dump() for s in plan.steps],
        confidence=intent.confidence,
    )


@app.post("/v2/execute")
async def execute_task(request: TaskRequest):
    """Execute a full data science workflow."""
    # Parse intent
    intent = intent_parser.parse(request.user_input)

    if request.dataset_path:
        intent.dataset_path = request.dataset_path
    if request.target_column:
        intent.target_column = request.target_column

    # Confidence check
    if not confidence_validator.validate_intent(intent):
        clarification = confidence_validator.generate_clarification(
            intent, request.user_input
        )
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Low confidence — clarification needed",
                "confidence": clarification.confidence,
                "questions": clarification.questions,
            },
        )

    # Dataset validation (if applicable)
    if intent.dataset_path and intent.target_column:
        ds_check = confidence_validator.validate_dataset(
            intent.dataset_path, intent.target_column
        )
        if not ds_check["passed"]:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Dataset quality too low",
                    "confidence": ds_check["confidence"],
                    "concerns": ds_check["concerns"],
                },
            )

    # Plan and execute
    plan = workflow_planner.plan(intent)
    result = supervisor.execute_plan(plan)

    return {
        "plan_id": plan.plan_id,
        "task_type": plan.task_type,
        **result,
    }


@app.get("/v2/telemetry")
async def get_telemetry():
    """Get current telemetry snapshot."""
    return telemetry.export_metrics()
