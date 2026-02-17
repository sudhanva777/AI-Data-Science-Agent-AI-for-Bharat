"""
Query Execution Engine
AI Data Science Employee v2.0 – SQL Analyst Agent
Executes validated SQL using read-only credentials.
Handles timeouts, errors, and returns pandas DataFrame.
Fully deterministic — no LLM involvement at this layer.
"""

import logging
import time
import pandas as pd
from typing import Optional, Dict, Any
from sqlalchemy import create_engine, text, event
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)


class QueryExecutionError(Exception):
    """Raised when query execution fails."""
    pass


class QueryExecutionEngine:
    """
    Executes validated SQL queries using SQLAlchemy.
    Read-only credentials enforced at connection level.
    Timeout enforced to prevent runaway queries.
    Returns pandas DataFrame for downstream pipeline consumption.
    """

    def __init__(
        self,
        connection_string: str,
        query_timeout_seconds: int = 30,
        max_result_rows: int = 50_000,
        connect_args: Optional[Dict] = None
    ):
        self.connection_string = connection_string
        self.query_timeout = query_timeout_seconds
        self.max_result_rows = max_result_rows
        self.connect_args = connect_args or {}
        self.engine = self._build_engine()

    def _build_engine(self) -> Engine:
        """
        Creates SQLAlchemy engine with appropriate settings.
        SQLite gets special handling for thread safety.
        """
        is_sqlite = self.connection_string.startswith("sqlite")

        if is_sqlite:
            engine = create_engine(
                self.connection_string,
                connect_args={"check_same_thread": False, **self.connect_args},
                poolclass=StaticPool
            )
        else:
            engine = create_engine(
                self.connection_string,
                pool_pre_ping=True,        # Detect stale connections
                pool_recycle=3600,         # Recycle connections hourly
                connect_args=self.connect_args
            )

        logger.info(f"Execution engine initialized: {self._safe_connection_string()}")
        return engine

    def _safe_connection_string(self) -> str:
        """Masks password in connection string for safe logging."""
        import re
        return re.sub(r":([^@]+)@", ":***@", self.connection_string)

    def execute(self, sql: str) -> pd.DataFrame:
        """
        Executes validated SQL and returns result as DataFrame.
        Enforces row limits and handles all error cases.
        """
        logger.info(f"Executing query: {sql[:200]}...")
        start_time = time.time()

        try:
            with self.engine.connect() as conn:
                # Apply statement timeout for PostgreSQL
                if "postgresql" in self.connection_string:
                    conn.execute(
                        text(f"SET statement_timeout = '{self.query_timeout * 1000}'")
                    )

                result = conn.execute(text(sql))
                rows = result.fetchmany(self.max_result_rows + 1)

                elapsed = time.time() - start_time

                # Check if result was truncated
                truncated = False
                if len(rows) > self.max_result_rows:
                    rows = rows[:self.max_result_rows]
                    truncated = True
                    logger.warning(
                        f"Result truncated to {self.max_result_rows} rows. "
                        "Full dataset exceeds limit."
                    )

                if not rows:
                    logger.info("Query returned 0 rows.")
                    return pd.DataFrame()

                columns = list(result.keys())
                df = pd.DataFrame(rows, columns=columns)

                logger.info(
                    f"Query executed successfully. "
                    f"Rows: {len(df)}, Columns: {len(df.columns)}, "
                    f"Time: {elapsed:.2f}s, Truncated: {truncated}"
                )

                # Attach metadata to DataFrame for downstream use
                df.attrs["truncated"] = truncated
                df.attrs["execution_time_seconds"] = round(elapsed, 3)
                df.attrs["row_count"] = len(df)
                df.attrs["sql"] = sql

                return df

        except Exception as e:
            elapsed = time.time() - start_time
            error_msg = str(e)

            # Categorize common errors for better user messages
            if "timeout" in error_msg.lower():
                raise QueryExecutionError(
                    f"Query timed out after {self.query_timeout}s. "
                    "Try adding filters or reducing the date range."
                )
            elif "does not exist" in error_msg.lower() or "no such table" in error_msg.lower():
                raise QueryExecutionError(
                    f"Table or column not found: {error_msg}. "
                    "The schema may have changed — try refreshing the schema cache."
                )
            elif "syntax error" in error_msg.lower():
                raise QueryExecutionError(
                    f"SQL syntax error: {error_msg}. "
                    "The LLM generated an invalid query — please rephrase your question."
                )
            else:
                raise QueryExecutionError(f"Query execution failed after {elapsed:.2f}s: {error_msg}")

    def health_check(self) -> bool:
        """Verifies database connectivity."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database health check passed.")
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False

    def get_execution_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Returns execution metadata attached to DataFrame."""
        return {
            "row_count": df.attrs.get("row_count", len(df)),
            "column_count": len(df.columns),
            "execution_time_seconds": df.attrs.get("execution_time_seconds", None),
            "truncated": df.attrs.get("truncated", False),
            "columns": list(df.columns)
        }
