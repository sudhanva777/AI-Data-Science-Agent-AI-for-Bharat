"""
Pipeline Router — mode-based routing between v1 and v2 execution engines.

v1 (Legacy): AutonomousExecutor runs the full pipeline directly.
v2 (Supervised): SupervisorRouter orchestrates agents with safety guards.

IMPORTANT: v2 does NOT replace v1. v2 orchestrates v1's modules through
tool wrappers. No logic is duplicated.
"""

import sys
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

# Ensure project root on path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_pipeline(
    data_path: str,
    target_column: str,
    mode: str = "v1",
    output_dir: Optional[str] = None,
    use_rl: bool = True,
) -> Dict[str, Any]:
    """
    Unified entry point for running the ML pipeline.

    Args:
        data_path: Path to CSV dataset
        target_column: Name of the target column
        mode: "v1" for legacy executor, "v2" for supervised orchestration
        output_dir: Output directory (auto-generated if None)
        use_rl: Enable RL optimization (v1 only)

    Returns:
        Dictionary with execution results and metadata
    """
    import os

    # HARD GUARD — NEVER REMOVE
    if not data_path or str(data_path).strip() == "":
        raise ValueError(
            "Pipeline blocked: dataset_path is empty. Upload dataset first."
        )

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Pipeline blocked: dataset not found -> {data_path}"
        )

    start_time = time.time()

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./outputs/run_{timestamp}"

    logger.info(f"Pipeline Router: mode={mode}, data={data_path}, target={target_column}")

    if mode == "v1":
        return _run_v1(data_path, target_column, output_dir, use_rl, start_time)
    elif mode == "v2":
        return _run_v2(data_path, target_column, output_dir, start_time)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'v1' or 'v2'.")


def _run_v1(
    data_path: str,
    target_column: str,
    output_dir: str,
    use_rl: bool,
    start_time: float,
) -> Dict[str, Any]:
    """Run via v1 AutonomousExecutor (legacy engine)."""
    from autonomous_executor import AutonomousExecutor

    executor = AutonomousExecutor(output_dir=output_dir)
    result = executor.execute(data_path, target_column)

    return {
        "mode": "v1",
        "status": result.get("status", "completed"),
        "output_dir": output_dir,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "result": result,
    }


def _run_v2(
    data_path: str,
    target_column: str,
    output_dir: str,
    start_time: float,
) -> Dict[str, Any]:
    """
    Run via v2 SupervisorRouter (supervised orchestration).

    Flow: IntentParser → ConfidenceValidator → WorkflowPlanner → SupervisorRouter
    """
    from ai_ds_v2.config import load_config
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

    config = load_config()

    # ── Infrastructure ──────────────────────────────
    telemetry = TelemetryManager()
    state_mgr = StateManager(checkpoint_dir=str(Path(output_dir) / "checkpoints"))
    audit = AuditLogger(log_dir=str(Path(output_dir) / "audit"), run_id="v2_pipeline")

    # ── Agents (call v1 modules through tool wrappers) ──
    agents = {
        "data_quality": DataQualityAgent(config={"timeout": config.get_agent_timeout("data_quality")}),
        "eda": EDAAgent(config={"timeout": config.get_agent_timeout("eda")}),
        "automl": AutoMLAgent(config={"timeout": config.get_agent_timeout("automl")}),
        "sql": SQLAgent(config={"timeout": config.get_agent_timeout("sql")}),
    }

    # ── Orchestration ───────────────────────────────
    intent_parser = IntentParser(llm_config={"model": config.llm.model})
    confidence_validator = ConfidenceValidator()
    workflow_planner = WorkflowPlanner(config=config)
    supervisor = SupervisorRouter(
        agents=agents,
        config=config,
        telemetry=telemetry,
        state_manager=state_mgr,
        audit_logger=audit,
    )

    # ── Step 1: Parse Intent ────────────────────────
    user_input = f"Train a model to predict {target_column} using {data_path}"
    intent = intent_parser.parse(user_input)
    intent.dataset_path = data_path
    intent.target_column = target_column

    logger.info(f"v2 IntentParser: task_type={intent.task_type}, confidence={intent.confidence}")

    # ── Step 2: Confidence Validation ───────────────
    if not confidence_validator.validate_intent(intent):
        clarification = confidence_validator.generate_clarification(intent, user_input)
        return {
            "mode": "v2",
            "status": "clarification_needed",
            "confidence": clarification.confidence,
            "questions": clarification.questions,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }

    # Dataset quality check
    ds_check = confidence_validator.validate_dataset(data_path, target_column)
    if not ds_check["passed"]:
        return {
            "mode": "v2",
            "status": "dataset_quality_too_low",
            "confidence": ds_check["confidence"],
            "concerns": ds_check["concerns"],
            "elapsed_seconds": round(time.time() - start_time, 2),
        }

    # ── Step 3: Plan Workflow ───────────────────────
    plan = workflow_planner.plan(intent)
    logger.info(f"v2 WorkflowPlanner: {plan.total_steps} steps planned")

    # ── Step 4: Execute via SupervisorRouter ────────
    # CRITICAL: Pass dataset_path so agents can use it!
    execution_context = {
        "dataset_path": data_path, # Standard key
        "data_path": data_path,    # Legacy key
        "target_column": target_column,
        "output_dir": output_dir,
        "mode": "v2"
    }
    
    logger.info(f"Pipeline Context: {execution_context}")
    logger.info(f"PIPELINE RECEIVED DATASET: {data_path}")
    result = supervisor.execute_plan(plan, context=execution_context)

    return {
        "mode": "v2",
        "status": result.get("status", "completed"),
        "plan_id": plan.plan_id,
        "task_type": plan.task_type,
        "output_dir": output_dir,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "telemetry": result.get("telemetry", {}),
        "result": result,
    }
