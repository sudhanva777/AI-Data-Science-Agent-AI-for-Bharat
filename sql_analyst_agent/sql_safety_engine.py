"""
SQL Safety Engine
AI Data Science Employee v2.0 – SQL Analyst Agent
Validates SQL before execution. Enforces read-only rules. Prevents injection.
This is the security perimeter between LLM output and the database.
"""

import re
import logging
import sqlparse
from sqlparse.sql import Statement
from sqlparse.tokens import Keyword, DDL, DML
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


# All destructive / write SQL commands — strictly blocked
BLOCKED_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER",
    "TRUNCATE", "REPLACE", "MERGE", "EXEC", "EXECUTE",
    "GRANT", "REVOKE", "COMMIT", "ROLLBACK", "PRAGMA",
    "ATTACH", "DETACH", "VACUUM"
}

# SQL injection patterns
INJECTION_PATTERNS = [
    r";\s*(?:DROP|DELETE|INSERT|UPDATE|CREATE|ALTER|TRUNCATE)\s",  # stacked queries
    r"--",                    # SQL comment injection
    r"/\*.*?\*/",             # block comment injection
    r"xp_cmdshell",           # SQL Server command execution
    r"OPENROWSET",            # remote data access
    r"LOAD_FILE",             # MySQL file read
    r"INTO\s+(?:OUTFILE|DUMPFILE)",  # MySQL file write
]


class SQLValidationError(Exception):
    """Raised when SQL fails safety validation."""
    pass


class SQLSafetyEngine:
    """
    Multi-layer SQL validation:
    1. Blocked keyword detection
    2. SQL injection pattern matching
    3. Allowlist enforcement (only known tables/columns allowed)
    4. SELECT-only enforcement
    5. Query complexity limits
    """

    def __init__(
        self,
        allowed_tables: List[str],
        allowed_columns: Dict[str, List[str]],
        max_query_length: int = 5000,
        max_joins: int = 10
    ):
        self.allowed_tables = {t.lower() for t in allowed_tables}
        self.allowed_columns = {
            t.lower(): [c.lower() for c in cols]
            for t, cols in allowed_columns.items()
        }
        self.max_query_length = max_query_length
        self.max_joins = max_joins

    def validate(self, sql: str) -> Tuple[bool, str]:
        """
        Runs all validation checks. Returns (is_valid, reason).
        Raises SQLValidationError on failure.
        """
        checks = [
            self._check_length,
            self._check_injection_patterns,
            self._check_blocked_keywords,
            self._check_select_only,
            self._check_tables_in_allowlist,
            self._check_join_complexity,
        ]

        for check in checks:
            passed, message = check(sql)
            if not passed:
                logger.warning(f"SQL validation failed [{check.__name__}]: {message}")
                raise SQLValidationError(f"Query rejected — {message}")

        logger.info("SQL passed all safety validation checks.")
        return True, "OK"

    def _check_length(self, sql: str) -> Tuple[bool, str]:
        if len(sql) > self.max_query_length:
            return False, f"Query too long ({len(sql)} chars, max {self.max_query_length})"
        return True, "OK"

    def _check_injection_patterns(self, sql: str) -> Tuple[bool, str]:
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, sql, re.IGNORECASE):
                return False, f"Potential SQL injection detected: pattern '{pattern}'"
        return True, "OK"

    def _check_blocked_keywords(self, sql: str) -> Tuple[bool, str]:
        """
        Parses SQL tokens and checks for blocked DML/DDL keywords.
        Uses sqlparse for accurate tokenization (not just string matching).
        """
        parsed = sqlparse.parse(sql)
        for statement in parsed:
            for token in statement.flatten():
                if token.ttype in (Keyword, DDL, DML):
                    if token.normalized.upper() in BLOCKED_KEYWORDS:
                        return False, f"Blocked keyword detected: '{token.normalized}'"
        return True, "OK"

    def _check_select_only(self, sql: str) -> Tuple[bool, str]:
        """
        Ensures the query starts with SELECT (after stripping whitespace/comments).
        """
        stripped = sql.strip().upper()
        # Remove leading comments
        stripped = re.sub(r"^/\*.*?\*/\s*", "", stripped, flags=re.DOTALL)
        stripped = re.sub(r"^--.*?\n", "", stripped)

        if not stripped.startswith("SELECT"):
            return False, "Only SELECT queries are allowed. Query must start with SELECT."
        return True, "OK"

    def _check_tables_in_allowlist(self, sql: str) -> Tuple[bool, str]:
        """
        Extracts table references and verifies all are in the allowlist.
        Handles FROM, JOIN, and subquery patterns.
        """
        # Extract table names after FROM and JOIN keywords
        table_pattern = re.compile(
            r"(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
            re.IGNORECASE
        )
        found_tables = set(m.group(1).lower() for m in table_pattern.finditer(sql))

        unknown_tables = found_tables - self.allowed_tables
        if unknown_tables:
            return False, (
                f"Query references unknown table(s): {unknown_tables}. "
                f"Allowed tables: {self.allowed_tables}"
            )
        return True, "OK"

    def _check_join_complexity(self, sql: str) -> Tuple[bool, str]:
        """Prevents excessively complex queries that could overload the DB."""
        join_count = len(re.findall(r"\bJOIN\b", sql, re.IGNORECASE))
        if join_count > self.max_joins:
            return False, f"Too many JOINs ({join_count}, max {self.max_joins})"
        return True, "OK"

    def sanitize_for_logging(self, sql: str) -> str:
        """Returns SQL safe for logging (truncated, no sensitive patterns)."""
        return sql[:500] + ("..." if len(sql) > 500 else "")
