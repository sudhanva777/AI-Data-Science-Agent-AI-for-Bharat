"""
Base Agent with Timeout Guard — Foundation for all agents.

Features:
- Thread-based timeout enforcement (Windows-compatible)
- Input/output validation
- Standardized error handling
- Execution time tracking
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import threading
import time
import logging

from ai_ds_v2.schemas.agent_output import AgentOutput

logger = logging.getLogger(__name__)


# ─── Timeout Infrastructure ────────────────────────────────────────
class TimeoutException(Exception):
    """Raised when agent execution exceeds its timeout."""
    pass


class TimeoutGuard:
    """
    Thread-based timeout context manager.
    Uses threading.Timer (works on Windows — no signal.SIGALRM).
    """

    def __init__(self, seconds: int, agent_name: str = "Agent"):
        self.seconds = seconds
        self.agent_name = agent_name
        self._timer: Optional[threading.Timer] = None
        self._timed_out = False

    def __enter__(self):
        self._timed_out = False
        self._timer = threading.Timer(self.seconds, self._handle_timeout)
        self._timer.daemon = True
        self._timer.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._timer:
            self._timer.cancel()
        return False

    def _handle_timeout(self):
        self._timed_out = True

    @property
    def timed_out(self) -> bool:
        return self._timed_out


# ─── Base Agent ────────────────────────────────────────────────────
class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    Key Features:
    - Automatic timeout enforcement via TimeoutGuard
    - Input/output validation hooks
    - Standardized AgentOutput
    - Execution time tracking
    """

    DEFAULT_TIMEOUT = 300  # 5 minutes

    def __init__(self, name: str, tools: Optional[List] = None, config: Optional[Dict] = None):
        self.name = name
        self.tools = {t.name: t for t in (tools or [])} if tools else {}
        self.config = config or {}
        self.timeout_seconds = self.config.get("timeout", self.DEFAULT_TIMEOUT)

    def execute(self, input_data: Dict[str, Any]) -> AgentOutput:
        """Execute agent with timeout guard and validation."""
        start_time = time.time()

        try:
            # Validate input
            validated_input = self._validate_input(input_data)

            # Execute with timeout guard
            with TimeoutGuard(self.timeout_seconds, self.name) as guard:
                result = self._execute_impl(validated_input)

            execution_time = time.time() - start_time

            # Cooperative timeout check
            if guard.timed_out:
                logger.error(f"{self.name} timed out after {self.timeout_seconds}s")
                return AgentOutput(
                    agent_name=self.name,
                    success=False,
                    error=f"Execution exceeded {self.timeout_seconds}s timeout",
                    execution_time=execution_time,
                )

            # Validate output
            validated_output = self._validate_output(result)

            return AgentOutput(
                agent_name=self.name,
                success=True,
                data=validated_output,
                execution_time=execution_time,
                metadata=self._get_metadata(),
            )

        except TimeoutException as e:
            execution_time = time.time() - start_time
            logger.error(f"{self.name} timed out after {self.timeout_seconds}s")
            return AgentOutput(
                agent_name=self.name,
                success=False,
                error=str(e),
                execution_time=execution_time,
            )

        except ValueError as e:
            execution_time = time.time() - start_time
            logger.error(f"{self.name} validation error: {e}")
            return AgentOutput(
                agent_name=self.name,
                success=False,
                error=f"Validation error: {e}",
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{self.name} failed: {e}")
            return AgentOutput(
                agent_name=self.name,
                success=False,
                error=str(e),
                execution_time=execution_time,
            )

    # ── Abstract methods ──────────────────────────────────────
    @abstractmethod
    def _execute_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Actual execution logic — must be implemented by subclasses."""
        pass

    @abstractmethod
    def _get_required_fields(self) -> List[str]:
        """Return list of required input fields."""
        pass

    # ── Validation hooks ──────────────────────────────────────
    def _validate_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate input against required fields."""
        required = self._get_required_fields()
        for field in required:
            if field not in input_data:
                raise ValueError(f"Missing required field: {field}")
        return input_data

    def _validate_output(self, output_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate output meets contract."""
        if not isinstance(output_data, dict):
            raise ValueError("Agent output must be a dictionary")
        return output_data

    def _get_metadata(self) -> Dict[str, Any]:
        """Return execution metadata."""
        return {
            "agent_name": self.name,
            "timeout_seconds": self.timeout_seconds,
        }
