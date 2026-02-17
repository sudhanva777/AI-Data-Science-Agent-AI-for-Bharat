"""
SQL Analyst Agent – Test Suite
Tests: SQL Safety Engine, Schema Manager, Full Agent Integration
Uses SQLite in-memory DB for isolation.
"""

import pytest
import sqlite3
import pandas as pd
from sqlalchemy import create_engine, text
from unittest.mock import MagicMock, patch

from sql_safety_engine import SQLSafetyEngine, SQLValidationError
from schema_manager import SchemaContextManager
from query_execution_engine import QueryExecutionEngine, QueryExecutionError
from response_formatter import ResponseFormatter


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def test_db_engine():
    """In-memory SQLite with sample data for tests."""
    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT,
                age INTEGER,
                region TEXT,
                revenue REAL,
                signup_date TEXT
            )
        """))
        conn.execute(text("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER,
                amount REAL,
                status TEXT,
                order_date TEXT
            )
        """))
        conn.execute(text("""
            INSERT INTO customers VALUES
                (1, 'Alice', 'alice@example.com', 30, 'North', 1500.0, '2023-01-15'),
                (2, 'Bob',   'bob@example.com',   45, 'South', 2200.0, '2023-03-01'),
                (3, 'Carol', 'carol@example.com', 28, 'North', 980.0,  '2023-06-20'),
                (4, 'Dave',  NULL,                52, 'East',  3100.0, '2022-12-01')
        """))
        conn.execute(text("""
            INSERT INTO orders VALUES
                (101, 1, 299.99, 'completed', '2024-01-10'),
                (102, 1, 149.50, 'completed', '2024-02-05'),
                (103, 2, 499.00, 'pending',   '2024-02-20'),
                (104, 3, 89.99,  'completed', '2024-03-01'),
                (105, 4, 750.00, 'completed', '2024-03-15')
        """))
        conn.commit()
    return engine


@pytest.fixture
def safety_engine():
    return SQLSafetyEngine(
        allowed_tables=["customers", "orders"],
        allowed_columns={
            "customers": ["id", "name", "email", "age", "region", "revenue", "signup_date"],
            "orders": ["order_id", "customer_id", "amount", "status", "order_date"]
        }
    )


# ── SQL Safety Engine Tests ────────────────────────────────────────────────────

class TestSQLSafetyEngine:

    def test_valid_select_passes(self, safety_engine):
        sql = "SELECT id, name FROM customers WHERE region = 'North';"
        valid, msg = safety_engine.validate(sql)
        assert valid is True

    def test_blocks_delete(self, safety_engine):
        with pytest.raises(SQLValidationError, match="Blocked keyword"):
            safety_engine.validate("DELETE FROM customers WHERE id = 1;")

    def test_blocks_drop(self, safety_engine):
        with pytest.raises(SQLValidationError):
            safety_engine.validate("DROP TABLE customers;")

    def test_blocks_insert(self, safety_engine):
        with pytest.raises(SQLValidationError):
            safety_engine.validate("INSERT INTO customers VALUES (5, 'Eve', null, 25, 'West', 0, '2024-01-01');")

    def test_blocks_update(self, safety_engine):
        with pytest.raises(SQLValidationError):
            safety_engine.validate("UPDATE customers SET name='Hacker' WHERE id=1;")

    def test_blocks_stacked_injection(self, safety_engine):
        sql = "SELECT * FROM customers; DROP TABLE customers;"
        with pytest.raises(SQLValidationError):
            safety_engine.validate(sql)

    def test_blocks_unknown_table(self, safety_engine):
        with pytest.raises(SQLValidationError, match="unknown table"):
            safety_engine.validate("SELECT * FROM secret_data;")

    def test_blocks_non_select(self, safety_engine):
        with pytest.raises(SQLValidationError, match="Blocked keyword"):
            safety_engine.validate("TRUNCATE TABLE customers;")

    def test_valid_join_passes(self, safety_engine):
        sql = """
            SELECT c.name, SUM(o.amount) as total
            FROM customers c
            JOIN orders o ON c.id = o.customer_id
            GROUP BY c.name;
        """
        valid, _ = safety_engine.validate(sql)
        assert valid is True


# ── Schema Manager Tests ───────────────────────────────────────────────────────

class TestSchemaManager:

    def test_extracts_tables(self, test_db_engine):
        manager = SchemaContextManager(test_db_engine)
        schema = manager.get_schema()
        assert "customers" in schema["tables"]
        assert "orders" in schema["tables"]

    def test_extracts_columns(self, test_db_engine):
        manager = SchemaContextManager(test_db_engine)
        schema = manager.get_schema()
        col_names = [c["name"] for c in schema["tables"]["customers"]["columns"]]
        assert "id" in col_names
        assert "email" in col_names
        assert "revenue" in col_names

    def test_builds_prompt_context(self, test_db_engine):
        manager = SchemaContextManager(test_db_engine)
        context = manager.build_prompt_context()
        assert "customers" in context
        assert "orders" in context
        assert "DATABASE SCHEMA" in context

    def test_cache_works(self, test_db_engine):
        manager = SchemaContextManager(test_db_engine)
        schema1 = manager.get_schema()
        schema2 = manager.get_schema()
        assert schema1 is schema2  # Same cached object

    def test_cache_invalidation(self, test_db_engine):
        manager = SchemaContextManager(test_db_engine)
        schema1 = manager.get_schema()
        manager.invalidate_cache()
        schema2 = manager.get_schema()
        assert schema1 is not schema2  # Freshly extracted


# ── Query Execution Engine Tests ───────────────────────────────────────────────

class TestQueryExecutionEngine:

    @pytest.fixture
    def exec_engine(self, test_db_engine):
        engine = QueryExecutionEngine.__new__(QueryExecutionEngine)
        engine.engine = test_db_engine
        engine.connection_string = "sqlite:///:memory:"
        engine.query_timeout = 30
        engine.max_result_rows = 50000
        return engine

    def test_executes_select(self, exec_engine):
        df = exec_engine.execute("SELECT * FROM customers;")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
        assert "name" in df.columns

    def test_returns_correct_row_count(self, exec_engine):
        df = exec_engine.execute("SELECT * FROM orders;")
        assert len(df) == 5

    def test_handles_empty_result(self, exec_engine):
        df = exec_engine.execute("SELECT * FROM customers WHERE age > 1000;")
        assert df.empty

    def test_aggregation_query(self, exec_engine):
        df = exec_engine.execute(
            "SELECT region, COUNT(*) as cnt FROM customers GROUP BY region;"
        )
        assert "region" in df.columns
        assert "cnt" in df.columns


# ── Response Formatter Tests ───────────────────────────────────────────────────

class TestResponseFormatter:

    def test_formats_dataframe_for_frontend(self):
        df = pd.DataFrame({
            "name": ["Alice", "Bob"],
            "revenue": [1500.0, 2200.0]
        })
        formatter = ResponseFormatter()
        result = formatter.format_for_frontend(df, "Who are the customers?", "SELECT * FROM customers;")
        assert result["status"] == "success"
        assert result["row_count"] == 2
        assert len(result["data"]) == 2

    def test_handles_empty_dataframe(self):
        df = pd.DataFrame()
        formatter = ResponseFormatter()
        result = formatter.format_for_frontend(df, "Show me nothing", "SELECT * FROM empty;")
        assert result["row_count"] == 0
        assert result["data"] == []

    def test_serializes_nan_as_null(self):
        import numpy as np
        df = pd.DataFrame({"value": [1.0, float("nan"), 3.0]})
        formatter = ResponseFormatter()
        result = formatter.format_for_frontend(df, "test", "SELECT value FROM t;")
        values = [r["value"] for r in result["data"]]
        assert values[1] is None  # NaN serialized as null

    def test_formats_error_response(self):
        formatter = ResponseFormatter()
        result = formatter.format_error(Exception("Test error"), "What happened?")
        assert result["status"] == "error"
        assert "Test error" in result["message"]


# ── Run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
