"""
Telemetry Manager for Autonomous Data Science System

Tracks execution metrics per agent step for observability:
- Execution time per agent
- Success/failure rates
- Memory usage
- Routing decisions
- Per-agent performance breakdown
"""

import time
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import defaultdict
from pathlib import Path


@dataclass
class ExecutionMetrics:
    """Metrics for a single agent execution."""
    agent_name: str
    execution_time_seconds: float
    success: bool
    memory_used_mb: int = 0
    error_type: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class TelemetrySnapshot:
    """Aggregated telemetry snapshot."""
    total_executions: int
    success_rate: float
    average_execution_time: float
    total_retries: int
    memory_usage_avg: float
    agent_performance: Dict[str, Dict[str, float]]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        return {
            "total_executions": self.total_executions,
            "success_rate": round(self.success_rate, 4),
            "average_execution_time": round(self.average_execution_time, 2),
            "total_retries": self.total_retries,
            "memory_usage_avg": round(self.memory_usage_avg, 1),
            "agent_performance": self.agent_performance,
            "timestamp": self.timestamp,
        }


class TelemetryManager:
    """
    Manages execution telemetry and performance metrics.

    Tracks:
    - Execution time per agent
    - Success rate
    - Retry count (failures)
    - Memory usage
    - Agent-specific performance
    """

    def __init__(self):
        self.metrics: List[ExecutionMetrics] = []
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
        metric = ExecutionMetrics(
            agent_name=agent_name,
            execution_time_seconds=execution_time,
            success=success,
            memory_used_mb=memory_used or 0,
            error_type=error_type,
        )
        self.metrics.append(metric)

    def log_routing(self, step_number: int, agent_name: str, total_steps: int):
        """Log a routing decision made by the Supervisor."""
        self.routing_log.append({
            "step_number": step_number,
            "agent_name": agent_name,
            "total_steps": total_steps,
            "timestamp": datetime.now().isoformat(),
        })

    def get_snapshot(self) -> TelemetrySnapshot:
        """Get current aggregated telemetry snapshot."""
        if not self.metrics:
            return TelemetrySnapshot(
                total_executions=0,
                success_rate=0.0,
                average_execution_time=0.0,
                total_retries=0,
                memory_usage_avg=0.0,
                agent_performance={},
            )

        total = len(self.metrics)
        successful = sum(1 for m in self.metrics if m.success)
        success_rate = successful / total if total else 0.0
        avg_time = sum(m.execution_time_seconds for m in self.metrics) / total
        avg_memory = sum(m.memory_used_mb for m in self.metrics) / total
        failures = sum(1 for m in self.metrics if not m.success)

        return TelemetrySnapshot(
            total_executions=total,
            success_rate=success_rate,
            average_execution_time=avg_time,
            total_retries=failures,
            memory_usage_avg=avg_memory,
            agent_performance=self._calculate_agent_performance(),
        )

    def _calculate_agent_performance(self) -> Dict[str, Dict[str, float]]:
        """Calculate per-agent performance metrics."""
        agent_data: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "success": 0, "total_time": 0.0}
        )

        for m in self.metrics:
            d = agent_data[m.agent_name]
            d["count"] += 1
            if m.success:
                d["success"] += 1
            d["total_time"] += m.execution_time_seconds

        result = {}
        for name, d in agent_data.items():
            result[name] = {
                "count": d["count"],
                "success_rate": round(d["success"] / d["count"], 4) if d["count"] else 0.0,
                "avg_time": round(d["total_time"] / d["count"], 2) if d["count"] else 0.0,
            }
        return result

    def export_metrics(self) -> Dict[str, Any]:
        """Export all metrics for external monitoring or persistence."""
        snapshot = self.get_snapshot()
        return {
            "snapshot": snapshot.to_dict(),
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
        """Persist telemetry data to a JSON file."""
        try:
            data = self.export_metrics()
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception:
            pass  # Telemetry must never block execution

    def reset(self):
        """Reset all metrics (useful for testing)."""
        self.metrics = []
        self.routing_log = []
        self.start_time = time.time()
