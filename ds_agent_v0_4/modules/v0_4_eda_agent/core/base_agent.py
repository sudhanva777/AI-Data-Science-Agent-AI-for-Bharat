"""
Base Agent class for all EDA agents
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging
from ..config.eda_config import AnalysisResult


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the EDA pipeline.
    
    All agents must implement the execute() method and follow
    the standard input/output contract.
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize base agent
        
        Args:
            name: Agent identifier
            config: Optional configuration dictionary
        """
        self.name = name
        self.config = config or {}
        self.logger = self._setup_logger()
        self._state = {}
        
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for the agent"""
        logger = logging.getLogger(f"EDA.{self.name}")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    @abstractmethod
    def execute(self, data: Any, context: Optional[Dict[str, Any]] = None) -> AnalysisResult:
        """
        Execute the agent's main task
        
        Args:
            data: Input data (DataFrame, dict, or other)
            context: Optional context information
            
        Returns:
            AnalysisResult object with standardized output
        """
        pass
    
    def validate_input(self, data: Any, required_keys: Optional[list] = None) -> bool:
        """
        Validate input data
        
        Args:
            data: Input to validate
            required_keys: Required keys if data is dict-like
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        if data is None:
            raise ValueError(f"{self.name}: Input data cannot be None")
        
        if required_keys and isinstance(data, dict):
            missing = set(required_keys) - set(data.keys())
            if missing:
                raise ValueError(f"{self.name}: Missing required keys: {missing}")
        
        return True
    
    def log_info(self, message: str):
        """Log info message"""
        self.logger.info(f"[{self.name}] {message}")
    
    def log_warning(self, message: str):
        """Log warning message"""
        self.logger.warning(f"[{self.name}] {message}")
    
    def log_error(self, message: str):
        """Log error message"""
        self.logger.error(f"[{self.name}] {message}")
    
    def update_state(self, key: str, value: Any):
        """Update internal state"""
        self._state[key] = value
    
    def get_state(self, key: str, default: Any = None) -> Any:
        """Get state value"""
        return self._state.get(key, default)
    
    def reset_state(self):
        """Reset internal state"""
        self._state = {}
