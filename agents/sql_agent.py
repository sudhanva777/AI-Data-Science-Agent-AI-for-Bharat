import duckdb
import pandas as pd

def run_sql(query: str):
    """
    Execute a read-only SQL query using DuckDB.
    Safety: Only allows SELECT statements.
    """
    query_clean = query.lower().strip()

    # Allow only SELECT statements
    if not query_clean.startswith("select"):
        return {
            "success": False,
            "error": "Safety Alert: Only SELECT queries allowed for safety."
        }

    # Double check for destructive keywords just in case
    if any(keyword in query.upper() for keyword in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE"]):
        return {"success": False, "error": "Safety Alert: Destructive actions are blocked."}

    try:
        # Use in-memory connection
        con = duckdb.connect()
        result = con.execute(query).df()
        return {"success": True, "data": result}

    except Exception as e:
        return {"success": False, "error": str(e)}
