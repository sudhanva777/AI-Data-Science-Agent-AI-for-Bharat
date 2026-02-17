"""
Supervisor Router — orchestrates agent execution with safety guards.

Features:
- Step limiter (MAX_EXECUTION_STEPS = 50)
- Retry backoff (exponential 2^n)
- Timeout enforcement per agent
- Telemetry + audit logging integration
- Checkpoint state persistence
"""

import time
import logging
from typing import Dict, Any, Optional

from ai_ds_v2.schemas.execution_plan import ExecutionPlan
from ai_ds_v2.schemas.agent_output import AgentOutput
from ai_ds_v2.infrastructure.telemetry_manager import TelemetryManager
from ai_ds_v2.infrastructure.state_manager import StateManager
from ai_ds_v2.infrastructure.audit_logger import AuditLogger
from ai_ds_v2.config import V2Config

logger = logging.getLogger(__name__)


class SupervisorRouter:
    """
    Orchestrates agent execution with production safety guards.

    Safety Features:
    - Step limiter (configurable, default 50)
    - Retry backoff (exponential 2^n, max 3 retries)
    - Per-agent timeout enforcement (via BaseAgent)
    - Telemetry recording for all executions
    - Audit logging for compliance
    - State checkpointing for resume capability
    """

    def __init__(
        self,
        agents: Dict[str, Any],
        config: V2Config,
        telemetry: Optional[TelemetryManager] = None,
        state_manager: Optional[StateManager] = None,
        audit_logger: Optional[AuditLogger] = None,
    ):
        self.agents = agents
        self.config = config
        self.max_steps = config.orchestration.max_execution_steps
        self.max_retries = config.orchestration.max_retries
        self.telemetry = telemetry or TelemetryManager()
        self.state_manager = state_manager
        self.audit = audit_logger

    def execute_plan(self, plan: ExecutionPlan, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Execute an entire plan with safety guards.

        Args:
            plan: The execution plan
            context: Global context (dataset_path, target_column)

        Returns:
            {
                "status": "completed" | "failed" | "step_limit_exceeded",
                "outputs": {step_number: AgentOutput},
                "errors": [str],
                "telemetry": TelemetrySnapshot,
            }
        """
        if context is None:
            context = {}
        outputs: Dict[int, AgentOutput] = {}
        errors: list = []
        step_counter = 0

        if self.audit:
            self.audit.log_event("PLAN_START", f"Executing plan {plan.plan_id} ({plan.total_steps} steps)")

        for step in plan.steps:
            # ── Step Limiter ──────────────────────────────
            if step_counter >= self.max_steps:
                msg = f"Step limit reached ({self.max_steps})"
                logger.error(msg)
                errors.append(msg)
                if self.audit:
                    self.audit.log_error(msg)
                return self._finalize("step_limit_exceeded", outputs, errors)

            step_counter += 1

            # ── Routing ──────────────────────────────────
            agent = self.agents.get(step.agent)
            if agent is None:
                msg = f"Agent '{step.agent}' not found"
                errors.append(msg)
                if self.audit:
                    self.audit.log_error(msg)
                continue

            self.telemetry.log_routing(step.step_number, step.agent, step_counter)
            if self.audit:
                self.audit.log_routing(step.step_number, step.agent)

            logger.info(
                f"Step {step_counter}/{self.max_steps}: "
                f"Routing to {step.agent}.{step.tool}"
            )

            # ── Build input ──────────────────────────────
            # Start with global context (dataset_path, etc.)
            input_data = context.copy()
            
            # Allow step to override context if input_from is specified
            if step.input_from is not None and step.input_from in outputs:
                prev = outputs[step.input_from]
                if prev.success:
                    input_data.update(prev.data)
            
            # Pass step configuration
            input_data["step_config"] = step.model_dump()

            # ── Execute with retry backoff ────────────────
            result = self._execute_with_retry(agent, step.agent, input_data)

            if result.success:
                outputs[step.step_number] = result
                if self.state_manager:
                    self.state_manager.record_agent_output(
                        step.step_number, result.data
                    )
            else:
                errors.append(result.error or f"{step.agent} failed")
                if self.audit:
                    self.audit.log_error(
                        result.error or "Unknown", agent_name=step.agent
                    )
                # Continue to next step (non-fatal per step)

        status = "completed" if not errors else "completed_with_errors"
        return self._finalize(status, outputs, errors)

    def _execute_with_retry(
        self, agent: Any, agent_name: str, input_data: Dict
    ) -> AgentOutput:
        """Execute agent with exponential backoff retry."""
        last_result = None

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                backoff = 2 ** (attempt - 1)
                logger.info(
                    f"Retry {attempt}/{self.max_retries} for {agent_name} "
                    f"after {backoff}s backoff"
                )
                if self.audit:
                    self.audit.log_retry(agent_name, attempt, self.max_retries)
                time.sleep(backoff)

            start_time = time.time()

            if self.audit:
                self.audit.log_agent_start(agent_name)

            try:
                result = agent.execute(input_data)
                execution_time = time.time() - start_time

                self.telemetry.record_execution(
                    agent_name=agent_name,
                    execution_time=execution_time,
                    success=result.success,
                    memory_used=self._get_memory_mb(),
                    error_type=None if result.success else "agent_error",
                )

                if self.audit:
                    self.audit.log_agent_complete(
                        agent_name, result.success, execution_time
                    )

                if result.success:
                    return result

                last_result = result

            except Exception as e:
                execution_time = time.time() - start_time
                self.telemetry.record_execution(
                    agent_name=agent_name,
                    execution_time=execution_time,
                    success=False,
                    error_type=type(e).__name__,
                )
                if self.audit:
                    self.audit.log_error(str(e), agent_name=agent_name)
                last_result = AgentOutput(
                    agent_name=agent_name,
                    success=False,
                    error=str(e),
                    execution_time=execution_time,
                )

        return last_result or AgentOutput(
            agent_name=agent_name,
            success=False,
            error="Max retries exceeded",
        )

    def _finalize(
        self, status: str, outputs: Dict[int, AgentOutput], errors: list
    ) -> Dict[str, Any]:
        """Finalize execution and return results."""
        snapshot = self.telemetry.get_snapshot()

        if self.audit:
            self.audit.log_event(
                "PLAN_COMPLETE",
                f"Status: {status}, Steps: {len(outputs)}, Errors: {len(errors)}",
            )
            self.audit.save_to_file()

        return {
            "status": status,
            "outputs": {
                k: v.model_dump() for k, v in outputs.items()
            },
            "errors": errors,
            "telemetry": snapshot.model_dump(),
        }

    @staticmethod
    def _get_memory_mb() -> int:
        """Get current process memory usage in MB."""
        try:
            import psutil
            return psutil.Process().memory_info().rss // 1024 // 1024
        except Exception:
            return 0
