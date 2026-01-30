"""
LLM Configuration for Ollama integration
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMConfig:
    """Configuration for local LLM via Ollama"""
    
    # Ollama connection
    base_url: str = "http://localhost:11434"
    model_name: str = "llama3:8b"  # Default model
    
    # Generation parameters
    temperature: float = 0.7
    max_tokens: int = 1000
    top_p: float = 0.9
    
    # Timeouts and retries
    timeout: int = 60  # seconds
    max_retries: int = 3
    retry_delay: int = 2  # seconds
    
    # Model-specific settings
    models_available: dict = None
    
    def __post_init__(self):
        if self.models_available is None:
            self.models_available = {
                "llama3.2": {"context_window": 8192, "best_for": "general"},
                "llama3.1": {"context_window": 128000, "best_for": "comprehensive"},
                "mistral": {"context_window": 8192, "best_for": "fast"},
                "codellama": {"context_window": 16384, "best_for": "technical"}
            }
    
    def get_model_info(self, model_name: Optional[str] = None) -> dict:
        """Get information about a specific model"""
        model = model_name or self.model_name
        return self.models_available.get(model, {})


# Prompt templates for different tasks
PROMPT_TEMPLATES = {
    "hypothesis_generation": """
You are an expert data scientist analyzing a dataset.

Dataset Summary:
{dataset_summary}

Business Context:
{business_context}

Current Findings:
{current_findings}

Task: Generate 3-5 specific, testable hypotheses about this data that would be valuable for {project_goal}.
Focus on relationships, patterns, or anomalies that could provide business value.

Format your response as a numbered list of hypotheses, each on a new line.
""",
    
    "insight_narration": """
You are an expert data analyst creating a narrative insight report.

Statistical Finding:
{statistical_result}

Business Context:
{business_context}

Task: Translate this statistical finding into a clear, business-focused insight.
- Explain what it means in plain language
- Highlight why it matters for {project_goal}
- Suggest potential actions or next steps

Keep your response concise (2-3 sentences) and actionable.
""",
    
    "anomaly_explanation": """
You are a data quality expert.

Anomaly Detected:
{anomaly_description}

Context:
{context}

Task: Provide possible explanations for this anomaly.
Consider data quality issues, business events, or legitimate patterns.

List 2-3 most likely explanations.
""",
    
    "correlation_interpretation": """
You are analyzing feature relationships.

Correlation Found:
{correlation_info}

Domain: {domain}
Target Variable: {target_variable}

Task: Interpret this correlation in the context of {project_goal}.
- Is this correlation expected or surprising?
- Could it be causal, coincidental, or due to confounding?
- What business implications does it have?

Provide a brief, insightful interpretation.
"""
}
