"""
Telemetry Manager — per-agent execution metrics and observability.

Features:
- Records execution time, success/failure, memory per agent
- Aggregated snapshots (success rate, avg time, per-agent breakdown)
- Routing decision logging
- File export for persistence
- Prometheus-ready metric export
"""

import time
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import defaultdict
from pathlib import Path

from ai_ds_v2.schemas.telemetry_snapshot import TelemetrySnapshot as TelemetrySnapshotSchema


class ExecutionMetric:
    """Metrics for a single agent execution."""

    __slots__ = (
        "agent_name", "execution_time_seconds", "success",
        "memory_used_mb", "error_type", "timestamp",
    )

    def __init__(
        self,
        agent_name: str,
        execution_time_seconds: float,
        success: bool,
        memory_used_mb: int = 0,
        error_type: Optional[str] = None,
    ):
        self.agent_name = agent_name
        self.execution_time_seconds = execution_time_seconds
        self.success = success
        self.memory_used_mb = memory_used_mb
        self.error_type = error_type
        self.timestamp = datetime.now().isoformat()


class TelemetryManager:
    """
    Manages execution telemetry and performance metrics.

    Tracks:
    - Execution time per agent
    - Success/failure rate
    - Retry count (failures)
    - Memory usage
    - Agent-specific performance breakdown
    """

    def __init__(self):
        self.metrics: List[ExecutionMetric] = []
        self.routing_log: List[Dict] = []
        self.start_time = time.time()

    def record_execution(
        self,
        agent_name: str,
        execution_time: float,
        success: bool,
        memory_used: Optional[int] = None,
        error_type: Optional[str] = None,
    ):
        """Record metrics for an agent execution."""
        self.metrics.append(ExecutionMetric(
            agent_name=agent_name,
            execution_time_seconds=execution_time,
            success=success,
            memory_used_mb=memory_used or 0,
            error_type=error_type,
        ))

    def log_routing(self, step_number: int, agent_name: str, total_steps: int):
        """Log a routing decision."""
        self.routing_log.append({
            "step_number": step_number,
            "agent_name": agent_name,
            "total_steps": total_steps,
            "timestamp": datetime.now().isoformat(),
        })

    def get_snapshot(self) -> TelemetrySnapshotSchema:
        """Get current aggregated telemetry snapshot."""
        if not self.metrics:
            return TelemetrySnapshotSchema()

        total = len(self.metrics)
        successful = sum(1 for m in self.metrics if m.success)

        return TelemetrySnapshotSchema(
            total_executions=total,
            success_rate=successful / total,
            average_execution_time=sum(m.execution_time_seconds for m in self.metrics) / total,
            total_retries=total - successful,
            memory_usage_avg=sum(m.memory_used_mb for m in self.metrics) / total,
            agent_performance=self._agent_performance(),
        )

    def _agent_performance(self) -> Dict[str, Dict[str, float]]:
        """Calculate per-agent performance metrics."""
        data: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "success": 0, "total_time": 0.0}
        )
        for m in self.metrics:
            d = data[m.agent_name]
            d["count"] += 1
            if m.success:
                d["success"] += 1
            d["total_time"] += m.execution_time_seconds

        return {
            name: {
                "count": d["count"],
                "success_rate": round(d["success"] / d["count"], 4),
                "avg_time": round(d["total_time"] / d["count"], 2),
            }
            for name, d in data.items()
        }

    def export_metrics(self) -> Dict[str, Any]:
        """Export all metrics for external monitoring."""
        snap = self.get_snapshot()
        return {
            "snapshot": snap.model_dump(),
            "detailed_metrics": [
                {
                    "agent_name": m.agent_name,
                    "execution_time_seconds": round(m.execution_time_seconds, 3),
                    "success": m.success,
                    "memory_used_mb": m.memory_used_mb,
                    "error_type": m.error_type,
                    "timestamp": m.timestamp,
                }
                for m in self.metrics
            ],
            "routing_log": self.routing_log,
            "uptime_seconds": round(time.time() - self.start_time, 2),
        }

    def save_to_file(self, path: Path):
        """Persist telemetry to JSON file."""
        try:
            with open(path, "w") as f:
                json.dump(self.export_metrics(), f, indent=2, default=str)
        except Exception:
            pass  # Telemetry must never block execution

    def reset(self):
        """Reset all metrics."""
        self.metrics = []
        self.routing_log = []
        self.start_time = time.time()
