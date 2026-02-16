"""
Execution plan schema — deterministic workflow steps.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional


class ExecutionStep(BaseModel):
    """A single step in an execution plan."""

    step_number: int
    agent: str = Field(description="Agent to execute this step")
    tool: str = Field(description="Tool to invoke within the agent")
    input_from: Optional[int] = Field(
        default=None, description="Step number to pull input from"
    )
    timeout_seconds: int = Field(default=300)
    description: str = ""


class ExecutionPlan(BaseModel):
    """Full execution plan for a workflow."""

    plan_id: str
    task_type: str
    steps: List[ExecutionStep]
    metadata: Dict = Field(default_factory=dict)

    @property
    def total_steps(self) -> int:
        return len(self.steps)
