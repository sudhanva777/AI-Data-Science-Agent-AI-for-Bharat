"""
SQL Analyst Agent – Main Orchestrator
AI Data Science Employee v2.0
Coordinates: Schema Manager → LLM Generator → Safety Engine → Execution Engine → Formatter
Integrates with v2.0 Supervisor routing.
"""

import logging
import uuid
from typing import Optional, Dict, Any
from datetime import datetime

from schema_manager import SchemaContextManager
from llm_sql_generator import LLMSQLGenerator
from sql_safety_engine import SQLSafetyEngine, SQLValidationError
from query_execution_engine import QueryExecutionEngine, QueryExecutionError
from response_formatter import ResponseFormatter

# Structured logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("SQLAnalystAgent")


class SQLAnalystAgent:
    """
    Full SQL Analyst Agent.

    Workflow:
    1. Schema Inspection   — extract and cache DB schema
    2. SQL Generation      — LLM converts question → SQL (reasoning only)
    3. SQL Validation      — safety engine validates before any execution
    4. Safe Execution      — deterministic query execution via read-only connection
    5. Post Processing     — format results for frontend or EDA Agent handoff

    Security contract:
    - LLM NEVER executes queries
    - Read-only DB credentials
    - Allowlist validation before every query
    - Full query logging for audit
    """

    def __init__(
        self,
        db_connection_string: str,
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "llama3",
        query_timeout_seconds: int = 30,
        max_result_rows: int = 50_000,
        schema_cache_ttl_minutes: int = 30,
        connect_args: Optional[Dict] = None
    ):
        logger.info("Initializing SQL Analyst Agent...")

        # Initialize all components
        self.execution_engine = QueryExecutionEngine(
            connection_string=db_connection_string,
            query_timeout_seconds=query_timeout_seconds,
            max_result_rows=max_result_rows,
            connect_args=connect_args or {}
        )

        self.schema_manager = SchemaContextManager(
            engine=self.execution_engine.engine,
            cache_ttl_minutes=schema_cache_ttl_minutes
        )

        self.llm_generator = LLMSQLGenerator(
            ollama_base_url=ollama_base_url,
            model_name=ollama_model,
            default_row_limit=min(1000, max_result_rows)
        )

        self.formatter = ResponseFormatter()

        # Safety engine initialized lazily after first schema load
        self._safety_engine: Optional[SQLSafetyEngine] = None

        logger.info("SQL Analyst Agent initialized successfully.")

    def _get_safety_engine(self) -> SQLSafetyEngine:
        """Lazily initializes safety engine with current allowlists from schema."""
        if self._safety_engine is None:
            allowed_tables = self.schema_manager.get_allowed_tables()
            allowed_columns = self.schema_manager.get_allowed_columns()
            self._safety_engine = SQLSafetyEngine(
                allowed_tables=allowed_tables,
                allowed_columns=allowed_columns
            )
        return self._safety_engine

    def run(
        self,
        question: str,
        forward_to_eda: bool = False,
        row_limit: Optional[int] = None,
        refresh_schema: bool = False
    ) -> Dict[str, Any]:
        """
        Main execution entry point. Called by Supervisor.

        Args:
            question: Natural language question from user
            forward_to_eda: If True, returns payload formatted for EDA & Insight Agent
            row_limit: Override default row limit
            refresh_schema: Force schema cache refresh

        Returns:
            Structured response dict (frontend format or EDA handoff format)
        """
        run_id = str(uuid.uuid4())[:8]
        start_time = datetime.now()
        sql_query = None

        logger.info(f"[{run_id}] Starting SQL Agent run. Question: '{question}'")

        try:
            # ── Step 1: Schema Inspection ──────────────────────────────────────
            logger.info(f"[{run_id}] Step 1/5: Loading schema context...")
            schema_context = self.schema_manager.build_prompt_context()

            if refresh_schema:
                self.schema_manager.invalidate_cache()
                self._safety_engine = None  # rebuild allowlists
                schema_context = self.schema_manager.build_prompt_context()

            # ── Step 2: SQL Generation (LLM reasoning layer) ───────────────────
            logger.info(f"[{run_id}] Step 2/5: Generating SQL from LLM...")
            sql_query = self.llm_generator.generate_sql(
                user_question=question,
                schema_context=schema_context,
                row_limit=row_limit
            )
            logger.info(f"[{run_id}] Generated SQL: {sql_query}")

            # ── Step 3: SQL Validation (safety perimeter) ──────────────────────
            logger.info(f"[{run_id}] Step 3/5: Validating SQL safety...")
            safety_engine = self._get_safety_engine()
            safety_engine.validate(sql_query)

            # ── Step 4: Safe Execution (deterministic) ─────────────────────────
            logger.info(f"[{run_id}] Step 4/5: Executing query...")
            result_df = self.execution_engine.execute(sql_query)

            # ── Step 5: Post Processing ────────────────────────────────────────
            logger.info(f"[{run_id}] Step 5/5: Formatting response...")

            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(
                f"[{run_id}] Run complete. "
                f"Rows: {len(result_df)}, Total time: {elapsed:.2f}s"
            )

            if forward_to_eda:
                return self.formatter.format_for_eda_agent(
                    df=result_df,
                    context={
                        "run_id": run_id,
                        "question": question,
                        "sql_query": sql_query,
                        "total_time_seconds": elapsed
                    }
                )

            return self.formatter.format_for_frontend(
                df=result_df,
                original_question=question,
                sql_query=sql_query
            )

        except ValueError as e:
            # LLM couldn't answer — not a system error, user-facing message
            logger.warning(f"[{run_id}] LLM answer failure: {e}")
            return self.formatter.format_error(e, question, sql_query)

        except SQLValidationError as e:
            logger.error(f"[{run_id}] SQL validation blocked: {e}")
            return self.formatter.format_error(
                Exception(f"Query was blocked by safety validation: {e}"),
                question,
                sql_query
            )

        except QueryExecutionError as e:
            logger.error(f"[{run_id}] Execution error: {e}")
            return self.formatter.format_error(e, question, sql_query)

        except RuntimeError as e:
            # LLM connectivity issues
            logger.error(f"[{run_id}] Runtime error: {e}")
            return self.formatter.format_error(e, question, sql_query)

        except Exception as e:
            logger.exception(f"[{run_id}] Unexpected error: {e}")
            return self.formatter.format_error(
                Exception(f"Unexpected error: {str(e)}"),
                question,
                sql_query
            )

    def health_check(self) -> Dict[str, bool]:
        """Checks all component health. Called by Monitoring Agent."""
        db_ok = self.execution_engine.health_check()
        llm_ok = self.llm_generator.health_check()
        schema_loaded = self.schema_manager._schema_cache is not None

        status = {
            "database": db_ok,
            "llm": llm_ok,
            "schema_cached": schema_loaded,
            "overall": db_ok and llm_ok
        }
        logger.info(f"Health check: {status}")
        return status

    def refresh_schema(self):
        """Force schema and safety engine refresh. Call after schema changes."""
        self.schema_manager.invalidate_cache()
        self._safety_engine = None
        self.schema_manager.get_schema()
        logger.info("Schema and safety engine refreshed.")
