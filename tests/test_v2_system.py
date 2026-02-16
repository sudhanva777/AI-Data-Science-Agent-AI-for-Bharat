"""
Comprehensive test suite for AI DS Employee v2.0.

Covers:
- BaseAgent timeout enforcement
- TelemetryManager recording and snapshots
- ConfidenceValidator (intent + dataset)
- WorkflowPlanner deterministic plans
- SupervisorRouter step limit + retry backoff
- IntentParser rule-based parsing
"""

import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, Any, List

import pytest
import pandas as pd
import numpy as np

# Add project root
sys.path.insert(0, str(Path(__file__).parent))

from ai_ds_v2.agents.base_agent import BaseAgent, TimeoutGuard
from ai_ds_v2.infrastructure.telemetry_manager import TelemetryManager
from ai_ds_v2.infrastructure.state_manager import StateManager
from ai_ds_v2.infrastructure.audit_logger import AuditLogger
from ai_ds_v2.orchestration.confidence_validator import ConfidenceValidator
from ai_ds_v2.orchestration.workflow_planner import WorkflowPlanner
from ai_ds_v2.orchestration.intent_parser import IntentParser
from ai_ds_v2.orchestration.supervisor_router import SupervisorRouter
from ai_ds_v2.schemas.task_intent import TaskIntent
from ai_ds_v2.schemas.agent_output import AgentOutput
from ai_ds_v2.config import V2Config, load_config


# ═══════════════════════════════════════════════════════════
#  TEST AGENTS (helpers)
# ═══════════════════════════════════════════════════════════

class FastAgent(BaseAgent):
    """Agent that completes instantly."""
    def _execute_impl(self, input_data):
        return {"result": "done", "message": "Fast agent completed"}
    def _get_required_fields(self):
        return []


class SlowAgent(BaseAgent):
    """Agent that sleeps for a configurable duration."""
    def _execute_impl(self, input_data):
        time.sleep(input_data.get("sleep_seconds", 10))
        return {"result": "done"}
    def _get_required_fields(self):
        return []


class FailingAgent(BaseAgent):
    """Agent that always raises an exception."""
    def _execute_impl(self, input_data):
        raise RuntimeError("Intentional failure for testing")
    def _get_required_fields(self):
        return []


# ═══════════════════════════════════════════════════════════
#  BASE AGENT + TIMEOUT TESTS
# ═══════════════════════════════════════════════════════════

class TestBaseAgent:
    def test_agent_success(self):
        agent = FastAgent(name="fast", config={"timeout": 5})
        result = agent.execute({})
        assert result.success is True
        assert result.data["result"] == "done"

    def test_agent_timeout_detection(self):
        agent = SlowAgent(name="slow", config={"timeout": 1})
        result = agent.execute({"sleep_seconds": 2})
        assert result.success is False
        assert "timeout" in result.error.lower()

    def test_agent_execution_time_tracking(self):
        agent = FastAgent(name="fast", config={"timeout": 5})
        result = agent.execute({})
        assert result.execution_time >= 0
        assert result.execution_time < 1

    def test_agent_failure_handling(self):
        agent = FailingAgent(name="failing", config={"timeout": 5})
        result = agent.execute({})
        assert result.success is False
        assert "Intentional failure" in result.error

    def test_agent_input_validation(self):
        class StrictAgent(BaseAgent):
            def _execute_impl(self, input_data):
                return {"ok": True}
            def _get_required_fields(self):
                return ["dataset_path"]

        agent = StrictAgent(name="strict", config={"timeout": 5})
        result = agent.execute({})  # Missing required field
        assert result.success is False
        assert "dataset_path" in result.error

    def test_agent_metadata(self):
        agent = FastAgent(name="fast", config={"timeout": 10})
        result = agent.execute({})
        assert result.metadata["agent_name"] == "fast"
        assert result.metadata["timeout_seconds"] == 10


class TestTimeoutGuard:
    def test_no_timeout(self):
        with TimeoutGuard(5, "test") as guard:
            time.sleep(0.1)
        assert guard.timed_out is False

    def test_timeout_detected(self):
        with TimeoutGuard(1, "test") as guard:
            time.sleep(1.5)
        assert guard.timed_out is True


# ═══════════════════════════════════════════════════════════
#  TELEMETRY MANAGER TESTS
# ═══════════════════════════════════════════════════════════

class TestTelemetryManager:
    def test_record_and_snapshot(self):
        tm = TelemetryManager()
        tm.record_execution("agent_a", 10.0, True, 100)
        tm.record_execution("agent_b", 5.0, False, 50)

        snap = tm.get_snapshot()
        assert snap.total_executions == 2
        assert snap.success_rate == 0.5
        assert snap.total_retries == 1

    def test_agent_performance(self):
        tm = TelemetryManager()
        tm.record_execution("profiler", 10.0, True, 100)
        tm.record_execution("profiler", 20.0, True, 200)

        snap = tm.get_snapshot()
        assert "profiler" in snap.agent_performance
        assert snap.agent_performance["profiler"]["success_rate"] == 1.0

    def test_routing_log(self):
        tm = TelemetryManager()
        tm.log_routing(1, "agent_a", 1)
        assert len(tm.routing_log) == 1

    def test_export(self):
        tm = TelemetryManager()
        tm.record_execution("test", 1.0, True)
        export = tm.export_metrics()
        assert "snapshot" in export
        assert "detailed_metrics" in export

    def test_empty_snapshot(self):
        tm = TelemetryManager()
        snap = tm.get_snapshot()
        assert snap.total_executions == 0

    def test_reset(self):
        tm = TelemetryManager()
        tm.record_execution("test", 1.0, True)
        tm.reset()
        assert len(tm.metrics) == 0


# ═══════════════════════════════════════════════════════════
#  STATE MANAGER TESTS
# ═══════════════════════════════════════════════════════════

class TestStateManager:
    def test_create_and_load(self, tmp_path):
        sm = StateManager(checkpoint_dir=str(tmp_path))
        state = sm.create_state("test_run")
        assert state.run_id == "test_run"
        assert state.status == "INITIALIZED"

        loaded = sm.load_state("test_run")
        assert loaded is not None
        assert loaded.run_id == "test_run"

    def test_update_state(self, tmp_path):
        sm = StateManager(checkpoint_dir=str(tmp_path))
        sm.create_state("test_run")
        sm.update_state(status="RUNNING", current_step=3)
        assert sm.state.status == "RUNNING"
        assert sm.state.current_step == 3


# ═══════════════════════════════════════════════════════════
#  CONFIDENCE VALIDATOR TESTS
# ═══════════════════════════════════════════════════════════

class TestConfidenceValidator:
    @pytest.fixture
    def good_csv(self, tmp_path):
        df = pd.DataFrame({
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
            "target": np.random.choice([0, 1], size=100),
        })
        path = tmp_path / "good.csv"
        df.to_csv(path, index=False)
        return str(path)

    def test_intent_high_confidence(self):
        cv = ConfidenceValidator()
        intent = TaskIntent(
            task_type="automl", dataset_path="data.csv",
            target_column="target", confidence=0.9,
        )
        assert cv.validate_intent(intent) is True

    def test_intent_low_confidence(self):
        cv = ConfidenceValidator()
        intent = TaskIntent(
            task_type="automl", dataset_path="data.csv",
            target_column="target", confidence=0.5,
        )
        assert cv.validate_intent(intent) is False

    def test_clarification_generation(self):
        cv = ConfidenceValidator()
        intent = TaskIntent(
            task_type="automl", dataset_path="",
            confidence=0.4,
        )
        clarification = cv.generate_clarification(intent, "do something")
        assert len(clarification.questions) > 0

    def test_dataset_passes(self, good_csv):
        cv = ConfidenceValidator()
        result = cv.validate_dataset(good_csv, "target")
        assert result["passed"] is True
        assert result["confidence"] >= 0.75

    def test_dataset_file_missing(self):
        cv = ConfidenceValidator()
        result = cv.validate_dataset("/nonexistent.csv", "target")
        assert result["passed"] is False
        assert result["confidence"] == 0.0


# ═══════════════════════════════════════════════════════════
#  INTENT PARSER TESTS
# ═══════════════════════════════════════════════════════════

class TestIntentParser:
    def test_parse_automl(self):
        parser = IntentParser()
        intent = parser.parse("Train a model on data.csv target: price")
        assert intent.task_type == "automl"
        assert intent.dataset_path == "data.csv"
        assert intent.target_column == "price"

    def test_parse_eda(self):
        parser = IntentParser()
        intent = parser.parse("Explore and visualize 'sales.csv'")
        assert intent.task_type == "eda"
        assert intent.dataset_path == "sales.csv"

    def test_parse_sql(self):
        parser = IntentParser()
        intent = parser.parse("Run a SQL query on the database")
        assert intent.task_type == "sql_query"


# ═══════════════════════════════════════════════════════════
#  WORKFLOW PLANNER TESTS
# ═══════════════════════════════════════════════════════════

class TestWorkflowPlanner:
    def test_automl_plan(self):
        planner = WorkflowPlanner(config=V2Config())
        intent = TaskIntent(
            task_type="automl", dataset_path="d.csv",
            target_column="t", confidence=0.9,
        )
        plan = planner.plan(intent)
        assert plan.task_type == "automl"
        assert plan.total_steps == 5

    def test_eda_plan(self):
        planner = WorkflowPlanner(config=V2Config())
        intent = TaskIntent(
            task_type="eda", dataset_path="d.csv", confidence=0.9,
        )
        plan = planner.plan(intent)
        assert plan.total_steps == 3

    def test_plan_has_timeouts(self):
        planner = WorkflowPlanner(config=V2Config())
        intent = TaskIntent(
            task_type="automl", dataset_path="d.csv",
            target_column="t", confidence=0.9,
        )
        plan = planner.plan(intent)
        for step in plan.steps:
            assert step.timeout_seconds > 0


# ═══════════════════════════════════════════════════════════
#  SUPERVISOR ROUTER TESTS
# ═══════════════════════════════════════════════════════════

class TestSupervisorRouter:
    def _make_supervisor(self) -> SupervisorRouter:
        agents = {
            "data_quality": FastAgent(name="data_quality", config={"timeout": 5}),
            "automl": FastAgent(name="automl", config={"timeout": 5}),
            "eda": FastAgent(name="eda", config={"timeout": 5}),
            "sql": FastAgent(name="sql", config={"timeout": 5}),
        }
        return SupervisorRouter(
            agents=agents,
            config=V2Config(),
            telemetry=TelemetryManager(),
        )

    def test_execute_plan(self):
        supervisor = self._make_supervisor()
        planner = WorkflowPlanner(config=V2Config())
        intent = TaskIntent(
            task_type="eda", dataset_path="d.csv", confidence=0.9,
        )
        plan = planner.plan(intent)
        result = supervisor.execute_plan(plan)
        assert result["status"] in ("completed", "completed_with_errors")

    def test_step_limit(self):
        config = V2Config()
        config.orchestration.max_execution_steps = 2

        agents = {"data_quality": FastAgent(name="data_quality", config={"timeout": 5})}
        supervisor = SupervisorRouter(agents=agents, config=config)

        # Create plan with 5 steps
        from ai_ds_v2.schemas.execution_plan import ExecutionPlan, ExecutionStep
        plan = ExecutionPlan(
            plan_id="test",
            task_type="automl",
            steps=[
                ExecutionStep(step_number=i, agent="data_quality", tool="profiler")
                for i in range(5)
            ],
        )
        result = supervisor.execute_plan(plan)
        assert result["status"] == "step_limit_exceeded"

    def test_retry_on_failure(self):
        agents = {"data_quality": FailingAgent(name="data_quality", config={"timeout": 5})}
        config = V2Config()
        config.orchestration.max_retries = 1  # Fast test

        supervisor = SupervisorRouter(agents=agents, config=config)

        from ai_ds_v2.schemas.execution_plan import ExecutionPlan, ExecutionStep
        plan = ExecutionPlan(
            plan_id="test",
            task_type="automl",
            steps=[ExecutionStep(step_number=0, agent="data_quality", tool="profiler")],
        )
        result = supervisor.execute_plan(plan)
        assert len(result["errors"]) > 0


# ═══════════════════════════════════════════════════════════
#  CONFIG TESTS
# ═══════════════════════════════════════════════════════════

class TestConfig:
    def test_default_config(self):
        config = V2Config()
        assert config.orchestration.max_execution_steps == 50
        assert config.orchestration.confidence_threshold == 0.75

    def test_agent_timeout(self):
        config = V2Config()
        assert config.get_agent_timeout("automl") == 3600
        assert config.get_agent_timeout("eda") == 600
        assert config.get_agent_timeout("unknown") == 300

    def test_load_config_fallback(self):
        config = load_config("/nonexistent/path.yaml")
        assert config.orchestration.max_execution_steps == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
