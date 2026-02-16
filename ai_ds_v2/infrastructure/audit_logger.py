"""
Audit Logger — structured audit logging for compliance and debugging.

Features:
- Structured JSON log entries
- Severity levels (INFO, WARN, ERROR, CRITICAL)
- Agent execution event tracking
- File + console output
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any


class AuditLogger:
    """
    Structured audit logger for the v2 system.

    Logs all significant events (agent executions, routing decisions,
    errors, retries) in a structured JSON format for compliance
    and post-mortem debugging.
    """

    def __init__(self, log_dir: str = "./audit_logs", run_id: str = "default"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._entries = []

        # Set up Python logger
        self._logger = logging.getLogger(f"audit.{run_id}")
        self._logger.setLevel(logging.DEBUG)

        # File handler
        fh = logging.FileHandler(self.log_dir / f"{run_id}.log")
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s"
        ))
        self._logger.addHandler(fh)

    def log_event(
        self,
        event_type: str,
        message: str,
        severity: str = "INFO",
        agent_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Log a structured audit event."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "event_type": event_type,
            "severity": severity,
            "message": message,
            "agent_name": agent_name,
            "metadata": metadata or {},
        }
        self._entries.append(entry)

        log_msg = f"[{event_type}] {message}"
        if agent_name:
            log_msg = f"[{agent_name}] {log_msg}"

        level = getattr(logging, severity.upper(), logging.INFO)
        self._logger.log(level, log_msg)

    def log_agent_start(self, agent_name: str, input_summary: str = ""):
        """Log agent execution start."""
        self.log_event(
            event_type="AGENT_START",
            message=f"Agent {agent_name} starting execution",
            agent_name=agent_name,
            metadata={"input_summary": input_summary},
        )

    def log_agent_complete(
        self, agent_name: str, success: bool, execution_time: float
    ):
        """Log agent execution completion."""
        self.log_event(
            event_type="AGENT_COMPLETE",
            message=f"Agent {agent_name} {'succeeded' if success else 'failed'} in {execution_time:.2f}s",
            severity="INFO" if success else "WARN",
            agent_name=agent_name,
            metadata={"success": success, "execution_time": execution_time},
        )

    def log_routing(self, step: int, agent_name: str):
        """Log a routing decision."""
        self.log_event(
            event_type="ROUTING",
            message=f"Step {step}: routing to {agent_name}",
            agent_name=agent_name,
            metadata={"step": step},
        )

    def log_error(self, message: str, agent_name: Optional[str] = None, error_type: str = ""):
        """Log an error."""
        self.log_event(
            event_type="ERROR",
            message=message,
            severity="ERROR",
            agent_name=agent_name,
            metadata={"error_type": error_type},
        )

    def log_retry(self, agent_name: str, attempt: int, max_retries: int):
        """Log a retry attempt."""
        self.log_event(
            event_type="RETRY",
            message=f"Retry {attempt}/{max_retries} for {agent_name}",
            severity="WARN",
            agent_name=agent_name,
            metadata={"attempt": attempt, "max_retries": max_retries},
        )

    def export_log(self) -> list:
        """Export all audit entries."""
        return list(self._entries)

    def save_to_file(self, path: Optional[Path] = None):
        """Save structured audit log to JSON file."""
        target = path or (self.log_dir / f"{self.run_id}_audit.json")
        try:
            with open(target, "w") as f:
                json.dump(self._entries, f, indent=2, default=str)
        except Exception:
            pass
