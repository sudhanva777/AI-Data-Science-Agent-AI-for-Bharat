"""
Telemetry snapshot schema.
"""

from pydantic import BaseModel, Field
from typing import Dict
from datetime import datetime


class TelemetrySnapshot(BaseModel):
    """Aggregated telemetry metrics snapshot."""

    total_executions: int = 0
    success_rate: float = 0.0
    average_execution_time: float = 0.0
    total_retries: int = 0
    memory_usage_avg: float = 0.0
    agent_performance: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)
