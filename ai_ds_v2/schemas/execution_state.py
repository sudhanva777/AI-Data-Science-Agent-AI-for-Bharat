"""
Execution state schema — tracks pipeline progress.
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from datetime import datetime


class ExecutionState(BaseModel):
    """Persisted execution state for resume capability."""

    run_id: str
    status: str = "INITIALIZED"
    current_step: int = 0
    step_counter: int = 0
    start_time: datetime = Field(default_factory=datetime.now)
    agent_outputs: Dict[int, Dict] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)
    retry_count: int = 0
    metadata: Dict = Field(default_factory=dict)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}
