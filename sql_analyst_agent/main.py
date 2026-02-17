"""
FastAPI Service – SQL Analyst Agent
AI Data Science Employee v2.0
Exposes SQL Agent as a stateless REST API.
Called by Supervisor or directly by frontend.
"""

import os
import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sql_analyst_agent import SQLAnalystAgent

logger = logging.getLogger("SQLAgentAPI")

# ── Configuration from environment variables ───────────────────────────────────
DB_CONNECTION = os.getenv("SQL_AGENT_DB_URL", "sqlite:///./data/sample.db")
OLLAMA_URL    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL  = os.getenv("OLLAMA_MODEL", "llama3")
QUERY_TIMEOUT = int(os.getenv("QUERY_TIMEOUT_SECONDS", "30"))
MAX_ROWS      = int(os.getenv("MAX_RESULT_ROWS", "10000"))

# Global agent instance (initialized at startup)
agent: Optional[SQLAnalystAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize agent on startup, clean up on shutdown."""
    global agent
    logger.info("Starting SQL Analyst Agent service...")
    agent = SQLAnalystAgent(
        db_connection_string=DB_CONNECTION,
        ollama_base_url=OLLAMA_URL,
        ollama_model=OLLAMA_MODEL,
        query_timeout_seconds=QUERY_TIMEOUT,
        max_result_rows=MAX_ROWS
    )
    # Pre-load schema on startup
    agent.schema_manager.get_schema()
    logger.info("SQL Analyst Agent service ready.")
    yield
    logger.info("SQL Analyst Agent service shutting down.")


app = FastAPI(
    title="SQL Analyst Agent",
    description="AI Data Science Employee v2.0 – SQL Analysis Service",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="Natural language question")
    forward_to_eda: bool = Field(False, description="Forward result to EDA & Insight Agent")
    row_limit: Optional[int] = Field(None, ge=1, le=50000, description="Override row limit")
    refresh_schema: bool = Field(False, description="Force schema cache refresh before query")


class HealthResponse(BaseModel):
    database: bool
    llm: bool
    schema_cached: bool
    overall: bool


class SchemaResponse(BaseModel):
    tables: dict
    table_count: int
    cached: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check health of all SQL Agent components.
    Called by Monitoring Agent and load balancer.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    return agent.health_check()


@app.get("/schema", tags=["Schema"])
async def get_schema(refresh: bool = False):
    """
    Returns the current database schema visible to the agent.
    Useful for frontend to show users what data is available.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    if refresh:
        agent.refresh_schema()

    schema = agent.schema_manager.get_schema()
    return {
        "tables": schema["tables"],
        "table_count": len(schema["tables"]),
        "cached": not refresh
    }


@app.post("/query", tags=["Query"])
async def run_query(request: QueryRequest):
    """
    Main endpoint. Accepts natural language question, returns structured SQL results.

    Flow:
    Schema → LLM → Validation → Execution → Response

    Called by:
    - Supervisor agent (supervisor routing)
    - Frontend React UI (direct user queries)
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    logger.info(f"Received query: '{request.question}'")

    result = agent.run(
        question=request.question,
        forward_to_eda=request.forward_to_eda,
        row_limit=request.row_limit,
        refresh_schema=request.refresh_schema
    )

    # If agent returned an error, surface it as HTTP 422 (unprocessable)
    if result.get("status") == "error":
        logger.warning(f"Query returned error: {result['message']}")
        raise HTTPException(status_code=422, detail=result["message"])

    return result


@app.post("/schema/refresh", tags=["Schema"])
async def refresh_schema(background_tasks: BackgroundTasks):
    """
    Triggers schema cache refresh in background.
    Call this after database schema changes.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    background_tasks.add_task(agent.refresh_schema)
    return {"message": "Schema refresh triggered in background."}


@app.get("/", tags=["System"])
async def root():
    return {
        "service": "SQL Analyst Agent",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs"
    }
