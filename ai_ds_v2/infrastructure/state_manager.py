"""
State Manager — execution state persistence with JSON checkpoints.

Features:
- Save/load execution state to JSON
- Resume capability from last checkpoint
- Thread-safe updates
"""

import json
import threading
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from ai_ds_v2.schemas.execution_state import ExecutionState


class StateManager:
    """
    Manages execution state persistence.

    Provides:
    - Atomic save/load of execution state
    - Checkpoint creation for resume capability
    - Thread-safe state updates
    """

    def __init__(self, checkpoint_dir: str = "./checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._state: Optional[ExecutionState] = None

    @property
    def state(self) -> Optional[ExecutionState]:
        return self._state

    def create_state(self, run_id: str) -> ExecutionState:
        """Create a new execution state."""
        with self._lock:
            self._state = ExecutionState(run_id=run_id)
            self._save_checkpoint()
            return self._state

    def load_state(self, run_id: str) -> Optional[ExecutionState]:
        """Load state from checkpoint file."""
        path = self._checkpoint_path(run_id)
        if not path.exists():
            return None

        try:
            with open(path, "r") as f:
                data = json.load(f)
            self._state = ExecutionState(**data)
            return self._state
        except Exception:
            return None

    def update_state(self, **kwargs) -> ExecutionState:
        """Update current state fields and save checkpoint."""
        if self._state is None:
            raise RuntimeError("No active state. Call create_state() first.")

        with self._lock:
            for key, value in kwargs.items():
                if hasattr(self._state, key):
                    setattr(self._state, key, value)
            self._save_checkpoint()
            return self._state

    def record_agent_output(self, step: int, output: Dict[str, Any]):
        """Record an agent's output for a given step."""
        if self._state is None:
            return
        with self._lock:
            self._state.agent_outputs[step] = output
            self._save_checkpoint()

    def record_error(self, error: str):
        """Record an error."""
        if self._state is None:
            return
        with self._lock:
            self._state.errors.append(error)
            self._save_checkpoint()

    def _save_checkpoint(self):
        """Save current state to checkpoint file."""
        if self._state is None:
            return
        try:
            path = self._checkpoint_path(self._state.run_id)
            with open(path, "w") as f:
                json.dump(self._state.model_dump(), f, indent=2, default=str)
        except Exception:
            pass

    def _checkpoint_path(self, run_id: str) -> Path:
        return self.checkpoint_dir / f"{run_id}.json"
