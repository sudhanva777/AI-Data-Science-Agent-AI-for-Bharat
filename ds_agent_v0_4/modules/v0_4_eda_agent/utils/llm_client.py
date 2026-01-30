"""
LLM Client for Ollama integration
"""
import requests
import json
import time
from typing import Dict, Any, Optional, List
import logging

from ..config.llm_config import LLMConfig, PROMPT_TEMPLATES


class OllamaClient:
    """
    Client for interacting with local Ollama LLM server
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize Ollama client
        
        Args:
            config: LLMConfig object with connection settings
        """
        self.config = config or LLMConfig()
        self.logger = logging.getLogger("EDA.OllamaClient")
        self._test_connection()
    
    def _test_connection(self) -> bool:
        """Test connection to Ollama server"""
        try:
            response = requests.get(
                f"{self.config.base_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                models = response.json().get("models", [])
                self.logger.info(f"Connected to Ollama. Available models: {len(models)}")
                return True
            else:
                self.logger.warning(f"Ollama server returned status {response.status_code}")
                return False
        except Exception as e:
            self.logger.warning(f"Could not connect to Ollama: {e}")
            self.logger.info("LLM features will be disabled. Install Ollama to enable.")
            return False
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Generate text using Ollama
        
        Args:
            prompt: Input prompt
            model: Model name (uses config default if not specified)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
        """
        model = model or self.config.model_name
        temperature = temperature or self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": self.config.top_p
            }
        }
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(
                    f"{self.config.base_url}/api/generate",
                    json=payload,
                    timeout=self.config.timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get("response", "")
                else:
                    self.logger.error(f"Ollama API error: {response.status_code}")
                    
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
        
        return "[LLM generation failed]"
    
    def generate_from_template(
        self,
        template_name: str,
        template_vars: Dict[str, Any],
        model: Optional[str] = None
    ) -> str:
        """
        Generate text using a predefined template
        
        Args:
            template_name: Name of template from PROMPT_TEMPLATES
            template_vars: Variables to fill in template
            model: Model to use
            
        Returns:
            Generated text
        """
        if template_name not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown template: {template_name}")
        
        template = PROMPT_TEMPLATES[template_name]
        prompt = template.format(**template_vars)
        
        return self.generate(prompt, model=model)
    
    def generate_structured(
        self,
        prompt: str,
        expected_format: str = "list",
        model: Optional[str] = None
    ) -> List[str]:
        """
        Generate structured output (list of items)
        
        Args:
            prompt: Input prompt
            expected_format: Expected output format ('list', 'dict', etc.)
            model: Model to use
            
        Returns:
            Parsed structured output
        """
        response = self.generate(prompt, model=model)
        
        if expected_format == "list":
            # Parse numbered or bulleted list
            lines = response.strip().split('\n')
            items = []
            for line in lines:
                line = line.strip()
                # Remove common list markers
                for marker in ['- ', '* ', '• ']:
                    if line.startswith(marker):
                        line = line[len(marker):]
                # Remove numbering
                if line and line[0].isdigit() and '. ' in line[:4]:
                    line = line.split('. ', 1)[1] if '. ' in line else line
                
                if line:
                    items.append(line)
            
            return items
        
        return [response]
    
    def check_available(self) -> bool:
        """Check if Ollama is available"""
        return self._test_connection()


class FallbackLLMClient:
    """
    Fallback client when Ollama is not available.
    Provides rule-based alternatives to LLM features.
    """
    
    def __init__(self):
        self.logger = logging.getLogger("EDA.FallbackLLM")
        self.logger.info("Using fallback LLM client (Ollama not available)")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate fallback response"""
        return "[LLM not available - install Ollama for AI-generated insights]"
    
    def generate_from_template(
        self,
        template_name: str,
        template_vars: Dict[str, Any],
        **kwargs
    ) -> str:
        """Generate fallback response from template"""
        if template_name == "hypothesis_generation":
            return self._fallback_hypotheses(template_vars)
        elif template_name == "insight_narration":
            return self._fallback_insight(template_vars)
        return "[LLM not available]"
    
    def generate_structured(self, prompt: str, **kwargs) -> List[str]:
        """Generate fallback structured output"""
        return ["[LLM not available - enable Ollama for hypothesis generation]"]
    
    def _fallback_hypotheses(self, vars: Dict) -> str:
        """Generate rule-based hypotheses"""
        hypotheses = [
            "Investigate correlations between high-priority features and target variable",
            "Examine temporal patterns if time-based features exist",
            "Check for feature interactions and non-linear relationships",
            "Validate data quality assumptions and outlier patterns"
        ]
        return "\n".join(f"{i+1}. {h}" for i, h in enumerate(hypotheses))
    
    def _fallback_insight(self, vars: Dict) -> str:
        """Generate rule-based insight"""
        return "Statistical finding detected. Review detailed analysis for numerical results."
    
    def check_available(self) -> bool:
        """Always returns False for fallback"""
        return False


def get_llm_client(config: Optional[LLMConfig] = None):
    """
    Factory function to get appropriate LLM client
    
    Args:
        config: LLMConfig object
        
    Returns:
        OllamaClient if available, FallbackLLMClient otherwise
    """
    try:
        client = OllamaClient(config)
        if client.check_available():
            return client
    except:
        pass
    
    return FallbackLLMClient()
