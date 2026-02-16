"""
Safety Contract Validator for Autonomous Data Science System

Enforces strict output safety rules on all agent responses to ensure:
- No None/null returns
- Valid JSON or string format
- Minimum output length
- Structured error handling
"""

import json
from typing import Any, Dict, List, Optional


class SafetyValidator:
    """
    Validates agent outputs against the Safety Contract.
    
    Rules enforced:
    1. Never None/null/empty
    2. Valid type (str or dict)
    3. Structured format compliance
    4. Error handling policy (safe fallbacks)
    6. Minimum output length (20 chars)
    """
    
    MINIMUM_LENGTH = 20
    SAFE_FALLBACK = "SAFE_FALLBACK_RESPONSE: insufficient_context"
    
    @staticmethod
    def validate_output(output: Any, expected_type: str = "any") -> Dict:
        """
        Validates agent output against Safety Contract rules.
        
        Args:
            output: Agent output to validate
            expected_type: Expected type ("string", "json", "any")
            
        Returns:
            {
                "valid": bool,
                "output": <sanitized_output>,
                "violations": [<rule_violations>]
            }
        """
        violations = []
        
        # Rule 1: Never None/null
        if output is None:
            violations.append("Rule 1: Output is None")
            return {
                "valid": False,
                "output": SafetyValidator.SAFE_FALLBACK,
                "violations": violations
            }
        
        # Handle dict/JSON outputs
        if isinstance(output, dict):
            return SafetyValidator._validate_dict(output, violations)
            
        # Handle string outputs
        if isinstance(output, str):
            return SafetyValidator._validate_string(output, violations)
            
        # Handle unexpected types (convert to string)
        violations.append(f"Rule 2: Unexpected type {type(output)}")
        output_str = str(output)
        
        if len(output_str) < SafetyValidator.MINIMUM_LENGTH:
            violations.append(f"Rule 6: Output too short ({len(output_str)} < {SafetyValidator.MINIMUM_LENGTH})")
            return {
                "valid": False,
                "output": SafetyValidator.SAFE_FALLBACK,
                "violations": violations
            }
            
        return {
            "valid": len(violations) == 0,
            "output": output_str,
            "violations": violations
        }
    
    @staticmethod
    def _validate_dict(output: Dict, violations: List[str]) -> Dict:
        """Validate dictionary/JSON output."""
        
        # Rule 3: Check for required keys
        if "status" not in output:
            violations.append("Rule 3: Missing 'status' key in dict output")
            
        # Convert to JSON string for length check
        try:
            output_str = json.dumps(output, default=str)
        except Exception as e:
            violations.append(f"Rule 2: Cannot serialize to JSON: {e}")
            return {
                "valid": False,
                "output": {"status": "error", "content": SafetyValidator.SAFE_FALLBACK},
                "violations": violations
            }
        
        # Rule 6: Minimum length
        if len(output_str) < SafetyValidator.MINIMUM_LENGTH:
            violations.append(f"Rule 6: Output too short ({len(output_str)} < {SafetyValidator.MINIMUM_LENGTH})")
            return {
                "valid": False,
                "output": {"status": "error", "content": SafetyValidator.SAFE_FALLBACK},
                "violations": violations
            }
            
        return {
            "valid": len(violations) == 0,
            "output": output,
            "violations": violations
        }
    
    @staticmethod
    def _validate_string(output: str, violations: List[str]) -> Dict:
        """Validate string output."""
        
        # Rule 6: Empty strings
        if len(output.strip()) == 0:
            violations.append("Rule 6: Empty string output")
            return {
                "valid": False,
                "output": SafetyValidator.SAFE_FALLBACK,
                "violations": violations
            }
        
        # Rule 6: Minimum length
        if len(output) < SafetyValidator.MINIMUM_LENGTH:
            violations.append(f"Rule 6: Output too short ({len(output)} < {SafetyValidator.MINIMUM_LENGTH})")
            return {
                "valid": False,
                "output": SafetyValidator.SAFE_FALLBACK,
                "violations": violations
            }
            
        return {
            "valid": len(violations) == 0,
            "output": output,
            "violations": violations
        }
    
    @staticmethod
    def create_safe_error_response(error_msg: str, context: str = "") -> Dict:
        """
        Creates a safe error response following Rule 4.
        
        Args:
            error_msg: Error message
            context: Additional context
            
        Returns:
            Safe structured error response
        """
        content = f"Operation could not be completed: {error_msg}"
        if context:
            content += f" Context: {context}"
            
        # Ensure minimum length
        if len(content) < SafetyValidator.MINIMUM_LENGTH:
            content += " Proceeding with default interpretation."
            
        return {
            "status": "error",
            "content": content,
            "fallback": True
        }
