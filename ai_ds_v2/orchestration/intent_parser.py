"""
Intent Parser — parses natural language into structured TaskIntent.

Features:
- LLM-based parsing with structured output
- Confidence scoring (0.0–1.0)
- Fallback for missing LLM (rule-based)
"""

import re
import os
from typing import Union, Optional

from ai_ds_v2.schemas.task_intent import TaskIntent
from ai_ds_v2.schemas.clarification_request import ClarificationRequest


class IntentParser:
    """
    Parses user input into structured TaskIntent.

    If an LLM is available, uses structured output parsing.
    Falls back to rule-based parsing otherwise.
    """

    TASK_TYPE_KEYWORDS = {
        "automl": ["train", "model", "predict", "classify", "regression", "automl", "ml"],
        "eda": ["eda", "explore", "analysis", "distribution", "correlation", "visualize", "plot"],
        "data_quality": ["quality", "profile", "clean", "missing", "outlier", "validate"],
        "sql_query": ["sql", "query", "database", "select", "join", "table"],
    }

    def __init__(self, llm_config: Optional[dict] = None):
        self.llm = None
        self.llm_config = llm_config or {}

        # Try to initialize LLM
        if llm_config and llm_config.get("model"):
            try:
                from langchain.chat_models import ChatOpenAI
                if os.environ.get("OPENAI_API_KEY"):
                    self.llm = ChatOpenAI(
                        model=llm_config.get("model", "gpt-4"),
                        temperature=llm_config.get("temperature", 0.0),
                    )
            except ImportError:
                pass

    def parse(self, user_input: str) -> Union[TaskIntent, ClarificationRequest]:
        """Parse user input into TaskIntent."""
        if self.llm:
            return self._parse_with_llm(user_input)
        return self._parse_rule_based(user_input)

    def _parse_rule_based(self, user_input: str) -> TaskIntent:
        """Rule-based fallback parser."""
        lower = user_input.lower()

        # Detect task type
        task_type = "automl"  # default
        best_score = 0
        for ttype, keywords in self.TASK_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in lower)
            if score > best_score:
                best_score = score
                task_type = ttype

        # Extract dataset path (simple pattern matching)
        dataset_path = ""
        path_patterns = [
            r'["\']([^"\']+\.csv)["\']',
            r'(\S+\.csv)',
            r'["\']([^"\']+\.parquet)["\']',
        ]
        for pattern in path_patterns:
            match = re.search(pattern, user_input)
            if match:
                dataset_path = match.group(1)
                break

        # Extract target column
        target_column = None
        target_patterns = [
            r'target[:\s]+["\']?(\w+)["\']?',
            r'predict[:\s]+["\']?(\w+)["\']?',
            r'column[:\s]+["\']?(\w+)["\']?',
        ]
        for pattern in target_patterns:
            match = re.search(pattern, lower)
            if match:
                target_column = match.group(1)
                break

        # Calculate confidence
        confidence = 0.5
        if dataset_path:
            confidence += 0.2
        if target_column:
            confidence += 0.15
        if best_score >= 2:
            confidence += 0.15

        confidence = min(1.0, confidence)

        return TaskIntent(
            task_type=task_type,
            dataset_path=dataset_path,
            target_column=target_column,
            confidence=confidence,
            parameters={},
        )

    def _parse_with_llm(self, user_input: str) -> Union[TaskIntent, ClarificationRequest]:
        """LLM-based parsing with structured output."""
        try:
            from langchain.output_parsers import PydanticOutputParser

            parser = PydanticOutputParser(pydantic_object=TaskIntent)

            prompt = f"""
Parse the following user request into a structured task intent.
Include a confidence score (0.0-1.0) for how well you understand the request.

User request: {user_input}

{parser.get_format_instructions()}
"""
            response = self.llm.invoke(prompt)
            return parser.parse(response.content)

        except Exception:
            # Fallback to rule-based
            return self._parse_rule_based(user_input)
