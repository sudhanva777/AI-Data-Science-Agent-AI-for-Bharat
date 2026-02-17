"""
LLM SQL Generator
AI Data Science Employee v2.0 – SQL Analyst Agent
Converts natural language questions to SQL using Ollama/Llama.
LLM is REASONING ONLY — never executes queries directly.
Temperature near-zero for maximum determinism.
"""

import re
import logging
import requests
from typing import Optional

logger = logging.getLogger(__name__)


SQL_PROMPT_TEMPLATE = """You are an expert SQL analyst. Your only job is to convert the user's question into a valid SQL SELECT query.

{schema_context}

STRICT RULES — you MUST follow all of these:
1. Output ONLY the raw SQL query. No explanation. No markdown. No backticks. No preamble.
2. Only use SELECT statements. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE.
3. Only use table names and column names that exist in the schema above.
4. Always use table aliases for clarity in JOINs.
5. If the question cannot be answered from the given schema, output exactly: CANNOT_ANSWER
6. Limit results to {row_limit} rows unless the user specifies otherwise.
7. Never use subqueries when a JOIN will work.
8. Always end the query with a semicolon.

User question: {user_question}

SQL Query:"""


class LLMSQLGenerator:
    """
    Uses Ollama local LLM to convert natural language to SQL.
    Deterministic configuration: temperature=0.0, strict prompt.
    LLM role: reasoning only. Execution happens in a separate deterministic layer.
    """

    def __init__(
        self,
        ollama_base_url: str = "http://localhost:11434",
        model_name: str = "llama3",
        default_row_limit: int = 1000,
        timeout_seconds: int = 60
    ):
        self.ollama_url = f"{ollama_base_url}/api/generate"
        self.model_name = model_name
        self.default_row_limit = default_row_limit
        self.timeout = timeout_seconds

    def generate_sql(
        self,
        user_question: str,
        schema_context: str,
        row_limit: Optional[int] = None
    ) -> str:
        """
        Sends natural language question + schema to LLM.
        Returns raw SQL string or raises ValueError if generation fails.
        """
        if not user_question.strip():
            raise ValueError("User question cannot be empty.")

        limit = row_limit or self.default_row_limit

        prompt = SQL_PROMPT_TEMPLATE.format(
            schema_context=schema_context,
            user_question=user_question.strip(),
            row_limit=limit
        )

        logger.info(f"Sending question to LLM: '{user_question}'")

        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,   # Maximum determinism
                        "top_p": 1.0,
                        "num_predict": 512    # SQL queries don't need more
                    }
                },
                timeout=self.timeout
            )
            response.raise_for_status()

        except requests.exceptions.Timeout:
            raise RuntimeError(f"LLM request timed out after {self.timeout}s.")
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.ollama_url}. "
                "Ensure Ollama is running: `ollama serve`"
            )
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"LLM API error: {e}")

        raw_output = response.json().get("response", "").strip()
        logger.info(f"LLM raw output: {raw_output[:200]}...")

        if not raw_output:
            raise RuntimeError("LLM returned empty response.")

        if raw_output.strip().upper() == "CANNOT_ANSWER":
            raise ValueError(
                f"The question '{user_question}' cannot be answered from the available schema. "
                "Try rephrasing or check that the relevant tables exist."
            )

        sql = self._clean_sql_output(raw_output)
        logger.info(f"Cleaned SQL: {sql}")
        return sql

    def _clean_sql_output(self, raw_output: str) -> str:
        """
        Strips markdown, backticks, extra text from LLM output.
        Returns only the SQL statement.
        """
        # Remove markdown code blocks
        cleaned = re.sub(r"```sql", "", raw_output, flags=re.IGNORECASE)
        cleaned = re.sub(r"```", "", cleaned)

        # Extract the first valid SELECT statement
        match = re.search(
            r"(SELECT\s+.+?;)",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL
        )
        if match:
            return match.group(1).strip()

        # Fallback: return cleaned output if it starts with SELECT
        cleaned = cleaned.strip()
        if cleaned.upper().startswith("SELECT"):
            # Ensure semicolon
            if not cleaned.endswith(";"):
                cleaned += ";"
            return cleaned

        raise ValueError(
            f"LLM did not return a valid SELECT statement. Output was: {raw_output[:300]}"
        )

    def health_check(self) -> bool:
        """Verify Ollama is reachable and model is loaded."""
        try:
            response = requests.get(
                f"{self.ollama_url.replace('/api/generate', '')}/api/tags",
                timeout=5
            )
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            if not any(self.model_name in m for m in models):
                logger.warning(
                    f"Model '{self.model_name}' not found in Ollama. "
                    f"Available: {models}. Run: ollama pull {self.model_name}"
                )
                return False
            logger.info(f"Ollama health check passed. Model '{self.model_name}' available.")
            return True
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False
