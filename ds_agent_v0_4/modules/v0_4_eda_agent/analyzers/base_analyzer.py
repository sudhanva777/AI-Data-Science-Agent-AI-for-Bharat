"""
Base Analyzer class for all statistical analyzers
"""
from abc import ABC, abstractmethod
from typing import Dict, Any
import logging

from ..config.eda_config import AnalysisResult, EDAConfig


class BaseAnalyzer(ABC):
    """
    Abstract base class for all analyzers in the EDA pipeline.
    """
    
    def __init__(self, name: str, config: EDAConfig):
        """
        Initialize base analyzer
        
        Args:
            name: Analyzer identifier
            config: EDAConfig object
        """
        self.name = name
        self.config = config
        self.logger = self._setup_logger()
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for the analyzer"""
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
    def execute(self, data: Any, context: Dict[str, Any]) -> AnalysisResult:
        """
        Execute the analyzer's main task
        
        Args:
            data: Input data (typically DataFrame)
            context: Analysis context from ContextAgent
            
        Returns:
            AnalysisResult object
        """
        pass
    
    def log_info(self, message: str):
        """Log info message"""
        self.logger.info(f"[{self.name}] {message}")
    
    def log_warning(self, message: str):
        """Log warning message"""
        self.logger.warning(f"[{self.name}] {message}")
    
    def log_error(self, message: str):
        """Log error message"""
        self.logger.error(f"[{self.name}] {message}")
