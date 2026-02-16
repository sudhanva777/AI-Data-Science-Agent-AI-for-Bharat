"""
Base Tool — abstract interface for all tools wrapping v1.0 modules.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class BaseTool(ABC):
    """
    Abstract base class for all tools.

    Tools are thin wrappers around v1.0 pipeline modules.
    They normalize inputs/outputs and handle errors.
    """

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tool with error handling."""
        try:
            validated = self._validate_input(input_data)
            result = self._run_impl(validated)
            return {"status": "success", "data": result}
        except Exception as e:
            logger.error(f"Tool {self.name} failed: {e}")
            return {"status": "error", "error": str(e)}

    @abstractmethod
    def _run_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Actual tool logic — implemented by subclasses."""
        pass

    def _validate_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate input data. Override for custom validation."""
        return input_data

    @abstractmethod
    def get_schema(self) -> Dict[str, Any]:
        """Return tool input/output schema description."""
        pass
