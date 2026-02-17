"""
Schema Context Manager
AI Data Science Employee v2.0 – SQL Analyst Agent
Extracts metadata from connected database and caches schema for LLM prompt injection.
"""

import logging
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


class SchemaContextManager:
    """
    Retrieves database schema (tables, columns, data types, row counts).
    Caches schema to avoid repeated expensive queries.
    Injects schema context into LLM prompts to prevent hallucination.
    """

    def __init__(self, engine: Engine, cache_ttl_minutes: int = 30):
        self.engine = engine
        self.cache_ttl = timedelta(minutes=cache_ttl_minutes)
        self._schema_cache: Optional[Dict] = None
        self._cache_timestamp: Optional[datetime] = None

    def _is_cache_valid(self) -> bool:
        if self._schema_cache is None or self._cache_timestamp is None:
            return False
        return datetime.now() - self._cache_timestamp < self.cache_ttl

    def get_schema(self, force_refresh: bool = False) -> Dict:
        """
        Returns full schema dict. Uses cache unless stale or forced refresh.
        """
        if not force_refresh and self._is_cache_valid():
            logger.info("Schema loaded from cache.")
            return self._schema_cache

        logger.info("Extracting schema from database...")
        schema = self._extract_schema()
        self._schema_cache = schema
        self._cache_timestamp = datetime.now()
        logger.info(f"Schema extracted. Tables found: {list(schema['tables'].keys())}")
        return schema

    def _extract_schema(self) -> Dict:
        """
        Extracts tables, columns, types, and sample row counts.
        """
        inspector = inspect(self.engine)
        schema = {"tables": {}}

        table_names = inspector.get_table_names()

        for table_name in table_names:
            columns = []
            for col in inspector.get_columns(table_name):
                columns.append({
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": col.get("nullable", True)
                })

            # Get foreign keys for JOIN awareness
            foreign_keys = []
            for fk in inspector.get_foreign_keys(table_name):
                foreign_keys.append({
                    "column": fk["constrained_columns"],
                    "references": f"{fk['referred_table']}.{fk['referred_columns']}"
                })

            # Lightweight row count
            row_count = self._get_row_count(table_name)

            schema["tables"][table_name] = {
                "columns": columns,
                "foreign_keys": foreign_keys,
                "row_count": row_count
            }

        return schema

    def _get_row_count(self, table_name: str) -> int:
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
                return result.scalar()
        except Exception as e:
            logger.warning(f"Could not get row count for {table_name}: {e}")
            return -1

    def get_allowed_tables(self) -> List[str]:
        """Returns list of table names for safety validation."""
        schema = self.get_schema()
        return list(schema["tables"].keys())

    def get_allowed_columns(self) -> Dict[str, List[str]]:
        """Returns dict of table -> [column names] for safety validation."""
        schema = self.get_schema()
        return {
            table: [col["name"] for col in info["columns"]]
            for table, info in schema["tables"].items()
        }

    def build_prompt_context(self) -> str:
        """
        Formats schema into a clean string for LLM prompt injection.
        Designed to minimize hallucination by giving exact column names and types.
        """
        schema = self.get_schema()
        lines = ["DATABASE SCHEMA:"]
        lines.append("=" * 50)

        for table_name, table_info in schema["tables"].items():
            lines.append(f"\nTable: {table_name} ({table_info['row_count']} rows)")
            lines.append("Columns:")
            for col in table_info["columns"]:
                nullable_str = "nullable" if col["nullable"] else "NOT NULL"
                lines.append(f"  - {col['name']} ({col['type']}, {nullable_str})")

            if table_info["foreign_keys"]:
                lines.append("Foreign Keys:")
                for fk in table_info["foreign_keys"]:
                    lines.append(f"  - {fk['column']} → {fk['references']}")

        lines.append("\n" + "=" * 50)
        return "\n".join(lines)

    def invalidate_cache(self):
        """Force cache refresh on next schema access."""
        self._schema_cache = None
        self._cache_timestamp = None
        logger.info("Schema cache invalidated.")
