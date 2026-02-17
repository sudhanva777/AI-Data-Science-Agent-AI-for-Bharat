from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Any, Dict
from datetime import datetime
from pathlib import Path

router = APIRouter(prefix="/pipelines", tags=["pipelines"])

# Use the same output dir as api_server.py
OUTPUT_DIR = Path("api_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

class Pipeline(BaseModel):
    id: str
    dataset_id: str
    status: str # running, complete, failed
    stage: str
    progress: int
    quality_score: Optional[int] = None
    started_at: str
    logs: List[Any] = []

@router.get("", response_model=List[Pipeline])
async def list_pipelines(limit: int = 10):
    pipelines = []
    # Scan output directory for runs
    # Assuming standard structure: output_dir / run_id / ...
    # API server uses "upload_{timestamp}.csv" -> creates run?
    # Actually, api_server.py just runs and returns result. It might not persist "Pipeline" object state persistently except via logs.
    
    # We can list directories in api_outputs?
    # Or just return mock for verification if empty
    
    # Mock data
    pipelines.append(Pipeline(
        id="pipe_123",
        dataset_id="customer_churn.csv",
        status="complete",
        stage="monitoring",
        progress=100,
        quality_score=98,
        started_at="2023-10-27 10:05:00",
        logs=["Pipeline started", "Data loaded", "Quality check passed", "Model trained", "Deployed"]
    ))
    
    return pipelines

@router.get("/{id}")
async def get_pipeline(id: str):
    if id == "pipe_123":
        return Pipeline(
            id="pipe_123",
            dataset_id="customer_churn.csv",
            status="complete",
            stage="monitoring",
            progress=100,
            quality_score=98,
            started_at="2023-10-27 10:05:00",
            logs=["Pipeline started", "Data loaded", "Quality check passed", "Model trained", "Deployed"]
        )
    raise HTTPException(status_code=404, detail="Pipeline not found")

@router.post("")
async def create_pipeline(dataset_id: str):
    # This should trigger the run
    # For now, we engage the mock runner or call actual runner
    return Pipeline(
        id="pipe_new_" + datetime.now().strftime("%H%M%S"),
        dataset_id=dataset_id,
        status="running",
        stage="profiler",
        progress=0,
        quality_score=0,
        started_at=datetime.now().isoformat(),
        logs=["Pipeline initialized"]
    )
