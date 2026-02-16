"""
Prompt Template Loader for LLM Agents with Safety Contract

Provides utilities to load prompt templates and format them with context.
"""

from pathlib import Path
from typing import Dict, Any


class PromptTemplateLoader:
    """Loads and formats prompt templates with Safety Contract enforcement."""
    
    PROMPTS_DIR = Path(__file__).parent / "prompts"
    
    @staticmethod
    def load_template(template_name: str) -> str:
        """
        Load a prompt template from the prompts directory.
        
        Args:
            template_name: Name of template file (e.g., 'insight_agent_prompt.txt')
            
        Returns:
            Template content as string
        """
        template_path = PromptTemplateLoader.PROMPTS_DIR / template_name
        
        if not template_path.exists():
            return PromptTemplateLoader._get_default_template()
            
        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"Warning: Failed to load template {template_name}: {e}")
            return PromptTemplateLoader._get_default_template()
    
    @staticmethod
    def format_template(template: str, **kwargs) -> str:
        """
        Format a template with provided context variables.
        
        Args:
            template: Template string
            **kwargs: Variables to substitute (e.g., profile=..., features=...)
            
        Returns:
            Formatted prompt
        """
        try:
            return template.format(**kwargs)
        except KeyError as e:
            print(f"Warning: Missing template variable: {e}")
            # Return template with available substitutions only
            available_keys = {k: v for k, v in kwargs.items() if f"{{{k}}}" in template}
            return template.format(**available_keys)
    
    @staticmethod
    def get_insight_prompt(profile: Dict[str, Any]) -> str:
        """Get formatted insight agent prompt."""
        template = PromptTemplateLoader.load_template("insight_agent_prompt.txt")
        return PromptTemplateLoader.format_template(template, profile=str(profile))
    
    @staticmethod
    def get_eda_prompt(dataset_info: Dict[str, Any], features: list) -> str:
        """Get formatted EDA agent prompt."""
        template = PromptTemplateLoader.load_template("eda_agent_prompt.txt")
        return PromptTemplateLoader.format_template(
            template,
            dataset_info=str(dataset_info),
            features=str(features)
        )
    
    @staticmethod
    def _get_default_template() -> str:
        """Fallback template if file loading fails."""
        return """
You are an AI agent in an autonomous data science system.

<SAFETY_CONTRACT>
1. NEVER return None or empty output
2. Return valid JSON or string
3. Minimum 20 character output
4. Professional, deterministic responses
</SAFETY_CONTRACT>

TASK: {task}

OUTPUT:
"""
