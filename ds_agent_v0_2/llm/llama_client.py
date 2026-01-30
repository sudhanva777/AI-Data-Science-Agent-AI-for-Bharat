"""
AI Data Science Employee v0.2 - LLM Client
Handles all LLM inference with strict guardrails
CRITICAL: LLM explains only, never decides
"""

from typing import Optional
from ds_agent_v0_2.config import LLM_CONFIG

class LlamaClient:
    """
    LLM interface with strict constraints
    PHILOSOPHY: Explanation only, zero decision-making
    """
    
    def __init__(self):
        self.model = LLM_CONFIG['model']
        self.temperature = LLM_CONFIG['temperature']
        self.top_p = LLM_CONFIG['top_p']
        self.max_tokens = LLM_CONFIG['max_tokens']
    
    def generate(self, prompt: str, system_message: Optional[str] = None) -> str:
        """
        Generate LLM response with strict parameters
        Returns explanation text only
        """
        
        try:
            from ollama import generate
            
            # Build full prompt with system message if provided
            full_prompt = prompt
            if system_message:
                full_prompt = f"{system_message}\n\n{prompt}"
            
            response = generate(
                model=self.model,
                prompt=full_prompt,
                options={
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "num_predict": self.max_tokens
                }
            )
            
            return response["response"].strip()
            
        except ImportError:
            return self._fallback_response()
        except Exception as e:
            print(f"⚠ LLM generation failed: {e}")
            return self._fallback_response()
    
    def _fallback_response(self) -> str:
        """Fallback when LLM unavailable"""
        return (
            "[LLM not available - install Ollama and pull llama3]\n"
            "Analysis complete. Review computed metrics above."
        )
    
    def explain_quality_report(self,
                              score: float,
                              verdict: str,
                              issues: list,
                              df_shape: tuple,
                              past_context: str = None) -> str:
        """
        Generate explanation for quality report
        Strict prompt prevents invention
        """
        
        system_message = """You are a STRICT data quality reviewer.

RULES (MANDATORY):
- DO NOT praise the dataset
- DO NOT say "looks good" or "generally clean"
- DO NOT guess the domain or business context
- DO NOT invent metrics not provided
- DO NOT soften language
- Explain issues and required actions in plain English
- Be direct and factual

Your output must be under 150 words."""
        
        # Group issues by severity
        critical = [i for i in issues if i['severity'] == 'CRITICAL']
        high = [i for i in issues if i['severity'] == 'HIGH']
        medium = [i for i in issues if i['severity'] == 'MEDIUM']
        
        # Build issues text
        issues_text = ""
        
        if critical:
            issues_text += "CRITICAL ISSUES:\n"
            for i in critical:
                issues_text += f"- {i['column']}: {i['metric']} → {i['suggested_action']}\n"
        
        if high:
            issues_text += "\nHIGH SEVERITY:\n"
            for i in high:
                issues_text += f"- {i['column']}: {i['metric']} → {i['suggested_action']}\n"
        
        if medium:
            issues_text += "\nMEDIUM SEVERITY:\n"
            for i in medium:
                issues_text += f"- {i['column']}: {i['metric']} → {i['suggested_action']}\n"
        
        if not issues_text:
            issues_text = "No significant issues detected.\n"
        
        # Build prompt
        prompt = f"""Dataset: {df_shape[0]:,} rows × {df_shape[1]} columns
Quality Score: {score}/100
Verdict: {verdict}

{issues_text}"""
        
        # Add past context if available
        if past_context:
            prompt += f"\n\nPAST ANALYSIS CONTEXT:\n{past_context}\n"
        
        prompt += """
Provide a 3-paragraph explanation:
1. Overall assessment based on the score
2. Most critical issues that must be addressed
3. Recommended next steps before analysis"""
        
        return self.generate(prompt, system_message)
    
    def explain_comparison(self,
                          current_score: float,
                          comparison_text: str,
                          trends_text: str) -> str:
        """
        Generate explanation for dataset comparison
        All comparisons are pre-computed
        """
        
        system_message = """You are a data quality trend analyst.

RULES:
- DO NOT invent comparisons
- DO NOT guess reasons for changes
- Explain the provided trends in plain English
- Be concise and factual

Output must be under 100 words."""
        
        prompt = f"""Current Quality Score: {current_score}/100

COMPUTED COMPARISONS:
{comparison_text}

DETECTED TRENDS:
{trends_text}

Explain what these trends mean for data quality monitoring."""
        
        return self.generate(prompt, system_message)