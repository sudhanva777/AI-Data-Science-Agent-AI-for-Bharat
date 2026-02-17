"""
FastAPI Deployment Server for AutoML Pipeline

Production-ready REST API providing:
- Single and batch predictions
- Model training with background jobs
- Model management (download, reports, explanations)
- Meta-learning endpoints
- Health monitoring

Usage:
    uvicorn api_server:app --reload --port 8000
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from datetime import datetime
import uuid
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Run & context management
from ds_agent_v0_6.utils.run_manager import create_run_dir, get_run_dir
from ds_agent_v0_6.utils.context_manager import create_context


# ==================== API Models ====================

class PredictionRequest(BaseModel):
    """Single prediction request"""
    features: Dict[str, Any] = Field(..., description="Feature values as key-value pairs")
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": {
                    "age": 35,
                    "income": 75000,
                    "credit_score": 720,
                    "category": "premium"
                }
            }
        }


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    instances: List[Dict[str, Any]] = Field(..., description="List of feature dictionaries")
    
    class Config:
        json_schema_extra = {
            "example": {
                "instances": [
                    {"age": 35, "income": 75000, "credit_score": 720},
                    {"age": 28, "income": 45000, "credit_score": 650}
                ]
            }
        }


class TrainingRequest(BaseModel):
    """Training pipeline request"""
    target_column: str = Field(..., description="Name of target column")
    use_rl: bool = Field(default=True, description="Enable RL optimization")
    insights_json: Optional[Dict] = Field(default=None, description="Optional pre-computed insights")


class PredictionResponse(BaseModel):
    """Prediction response"""
    prediction: Any
    probability: Optional[List[float]] = None
    model_name: str
    timestamp: str


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None
    model_name: str
    count: int
    timestamp: str


class TrainingResponse(BaseModel):
    """Training response"""
    job_id: str
    status: str
    message: str


class JobStatus(BaseModel):
    """Training job status"""
    job_id: str
    status: str  # queued, running, completed, failed
    progress: int  # 0-100
    result: Optional[Dict] = None
    error: Optional[str] = None


# ==================== FastAPI App ====================

app = FastAPI(
    title="AutoML API",
    description="Production ML pipeline with AutoML, RL, and vector memory",
    version="0.8.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# New API Routers (DataMind UI)
from api.routers import datasets, models, pipelines, monitoring

app.include_router(datasets.router, prefix="/api/v1")
app.include_router(models.router, prefix="/api/v1")
app.include_router(pipelines.router, prefix="/api/v1")
app.include_router(monitoring.router, prefix="/api/v1")

# ==================== Pipeline Context Middleware ====================

_TRAINING_ROUTES = {"/train", "/run-pipeline"}


@app.middleware("http")
async def pipeline_context_middleware(request: Request, call_next):
    """
    Auto-initialise Run Manager and Global Context for training requests.

    Best-effort: failures are logged but never block the request.
    """
    if request.method == "POST" and request.url.path in _TRAINING_ROUTES:
        try:
            body_bytes = await request.body()
            body_json = json.loads(body_bytes) if body_bytes else {}

            run_dir = create_run_dir()
            create_context(
                run_dir=str(get_run_dir()),
                target_column=body_json.get("target_column"),
                problem_type=body_json.get("problem_type"),
            )

            # Re-inject body so the endpoint can still read it
            async def _receive():
                return {"type": "http.request", "body": body_bytes}

            request._receive = _receive
        except Exception as exc:
            print(f"⚠️ Middleware context init (best-effort): {exc}")

    response = await call_next(request)
    return response


# Global state
MODELS = {}  # Loaded models cache (legacy)
BUNDLES = {}  # Loaded inference bundles (production)
JOBS = {}    # Training jobs status
OUTPUT_DIR = Path("./api_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Infrastructure (lazy init)
_qdrant = None
_mlflow = None
_active_bundle = None  # Currently loaded bundle for /predict


def get_qdrant():
    """Get or create Qdrant manager."""
    global _qdrant
    if _qdrant is None:
        try:
            from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager
            _qdrant = EnhancedQdrantManager()
        except Exception as e:
            print(f"Qdrant init failed: {e}")
    return _qdrant


def get_mlflow():
    """Get or create MLflow tracker."""
    global _mlflow
    if _mlflow is None:
        try:
            from infrastructure.mlflow_integration import AutoMLTracker
            _mlflow = AutoMLTracker()
        except Exception as e:
            print(f"MLflow init failed: {e}")
    return _mlflow


# ==================== Utility Functions ====================

def load_bundle(run_path: str = "./outputs"):
    """
    Load inference bundle (production-grade).
    
    WHY BUNDLE?: The bundle contains BOTH the preprocessor and model,
    ensuring inference uses the EXACT same transformations as training.
    """
    global _active_bundle
    
    # If already loaded, return cached
    if run_path in BUNDLES:
        _active_bundle = BUNDLES[run_path]
        return _active_bundle
    
    # Look for bundle
    bundle_path = Path(run_path) / "model_bundle.pkl"
    
    if bundle_path.exists():
        # Production path: use bundle
        from inference_bundle import InferenceBundle
        bundle = InferenceBundle.load(bundle_path)
        BUNDLES[run_path] = bundle
        _active_bundle = bundle
        print(f"✓ Loaded inference bundle: {bundle_path}")
        return bundle
    else:
        # Backward compatibility: no bundle, return None
        print(f"⚠️ No bundle found at {bundle_path}, falling back to legacy mode")
        return None


def load_model(model_path: str = "./outputs/best_model.pkl"):
    """Load trained model (legacy fallback)."""
    if model_path not in MODELS:
        if not Path(model_path).exists():
            raise HTTPException(status_code=404, detail="Model not found. Train a model first.")
        MODELS[model_path] = joblib.load(model_path)
    return MODELS[model_path]


def get_model_info(report_path: str = "./outputs/evaluation_report.json"):
    """Get model metadata."""
    if not Path(report_path).exists():
        return {"model_name": "unknown"}
    with open(report_path, 'r') as f:
        return json.load(f)


# ==================== Health & Info Endpoints ====================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "AutoML API",
        "version": "0.8.0",
        "status": "healthy",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "train": "/train",
            "models": "/models",
            "jobs": "/jobs/{job_id}"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    qdrant = get_qdrant()
    
    # Check Qdrant
    qdrant_status = "disconnected"
    qdrant_health = {}
    if qdrant:
        try:
            qdrant_health = qdrant.health_check()
            qdrant_status = qdrant_health.get('qdrant', 'disconnected')
        except Exception as e:
            qdrant_health = {"error": str(e)}
    
    # Check if model exists
    model_exists = Path("./outputs/best_model.pkl").exists()
    
    return {
        "status": "healthy" if model_exists else "degraded",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "qdrant": qdrant_status,
            "model_loaded": model_exists
        },
        "qdrant_collections": qdrant_health.get('collections', [])
    }


@app.get("/models")
async def list_models():
    """List available models"""
    model_path = Path("./outputs/best_model.pkl")
    
    if not model_path.exists():
        return {
            "models": [],
            "message": "No trained models found. Use /train endpoint first."
        }
    
    info = get_model_info()
    
    return {
        "models": [
            {
                "path": str(model_path),
                "model_name": info.get('model_name', 'unknown'),
                "metrics": info.get('metrics', {}),
                "created": model_path.stat().st_mtime,
                "size_mb": model_path.stat().st_size / (1024 * 1024)
            }
        ]
    }


# ==================== Prediction Endpoints ====================

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Single prediction endpoint.
    
    PRODUCTION MODE: Accepts RAW input features (before preprocessing).
    The same preprocessing pipeline used during training is applied automatically.
    
    LEGACY MODE: If no bundle exists, expects pre-processed features.
    
    Example:
    ```
    POST /predict
    {
        "features": {
            "show_id": "s100",
            "type": "Movie",
            "title": "Example Movie",
            "release_year": 2020,
            "rating": "PG-13",
            "duration": "90 min",
            ...
        }
    }
    ```
    """
    try:
        # Try to load bundle (production mode)
        bundle = load_bundle("./outputs")
        
        if bundle is not None:
            # PRODUCTION: Use bundle (applies preprocessing)
            df = pd.DataFrame([request.features])
            
            # Validate input
            validation = bundle.validate_input(df)
            if not validation["valid"]:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Input validation failed: {validation['errors']}"
                )
            
            # Predict using bundle (preprocessing + model)
            prediction = bundle.predict(df, validate=False)[0]
            
            # Get probabilities if available
            probability = None
            proba = bundle.predict_proba(df, validate=False)
            if proba is not None:
                probability = proba[0].tolist()
            
            return PredictionResponse(
                prediction=prediction.item() if isinstance(prediction, np.generic) else prediction,
                probability=probability,
                model_name=bundle.model_name,
                timestamp=datetime.now().isoformat()
            )
        else:
            # LEGACY: Use raw model (no preprocessing)
            model = load_model()
            model_info = get_model_info()
            
            df = pd.DataFrame([request.features])
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.fillna(0)
            
            prediction = model.predict(df)[0]
            
            probability = None
            if hasattr(model, 'predict_proba'):
                probability = model.predict_proba(df)[0].tolist()
            
            return PredictionResponse(
                prediction=prediction.item() if isinstance(prediction, np.generic) else prediction,
                probability=probability,
                model_name=model_info.get('model_name', 'unknown'),
                timestamp=datetime.now().isoformat()
            )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """
    Batch prediction endpoint.
    
    PRODUCTION MODE: Accepts RAW input features (before preprocessing).
    The same preprocessing pipeline used during training is applied automatically.
    
    Example:
    ```
    POST /predict/batch
    {
        "instances": [
            {"type": "Movie", "release_year": 2020, "rating": "PG-13", ...},
            {"type": "TV Show", "release_year": 2021, "rating": "TV-MA", ...}
        ]
    }
    ```
    """
    try:
        # Try to load bundle (production mode)
        bundle = load_bundle("./outputs")
        
        if bundle is not None:
            # PRODUCTION: Use bundle
            df = pd.DataFrame(request.instances)
            
            # Validate input
            validation = bundle.validate_input(df)
            if not validation["valid"]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Input validation failed: {validation['errors']}"
                )
            
            # Predict using bundle
            predictions = bundle.predict(df, validate=False)
            
            probabilities = None
            proba = bundle.predict_proba(df, validate=False)
            if proba is not None:
                probabilities = proba.tolist()
            
            return BatchPredictionResponse(
                predictions=[p.item() if isinstance(p, np.generic) else p for p in predictions],
                probabilities=probabilities,
                model_name=bundle.model_name,
                count=len(predictions),
                timestamp=datetime.now().isoformat()
            )
        else:
            # LEGACY: Use raw model
            model = load_model()
            model_info = get_model_info()
            
            df = pd.DataFrame(request.instances)
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.fillna(0)
            
            predictions = model.predict(df)
            
            probabilities = None
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(df).tolist()
            
            return BatchPredictionResponse(
                predictions=[p.item() if isinstance(p, np.generic) else p for p in predictions],
                probabilities=probabilities,
                model_name=model_info.get('model_name', 'unknown'),
                count=len(predictions),
                timestamp=datetime.now().isoformat()
            )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


# ==================== Training Endpoints ====================

async def run_training_job(job_id: str, data_path: str, target_col: str, 
                          use_rl: bool, insights: Optional[Dict]):
    """Background training task"""
    try:
        JOBS[job_id]['status'] = 'running'
        JOBS[job_id]['progress'] = 10
        
        # Run dir + context are now set by middleware.
        # Resolve the current run dir (may fall back to job-level dir).
        try:
            run_dir = get_run_dir()
        except RuntimeError:
            # Fallback: middleware did not fire (e.g. background re-entry)
            run_dir = create_run_dir(base_dir=str(OUTPUT_DIR / job_id))
            create_context(
                run_dir=str(run_dir),
                target_column=target_col,
                problem_type=None
            )
        
        # Import pipeline
        from main_pipeline_integrated import CompletePipeline
        
        # Create pipeline
        pipeline = CompletePipeline(use_existing_v05=True, use_rl=use_rl)
        
        JOBS[job_id]['progress'] = 30
        
        # Run pipeline
        results = pipeline.run(
            data_path=data_path,
            target_col=target_col,
            insights_path=None,
            output_dir=str(run_dir)
        )
        
        JOBS[job_id]['status'] = 'completed'
        JOBS[job_id]['progress'] = 100
        JOBS[job_id]['result'] = {
            'model_name': results['model_name'],
            'metrics': results['metrics'],
            'output_dir': str(run_dir),
            'run_dir': str(run_dir)
        }
        
    except Exception as e:
        JOBS[job_id]['status'] = 'failed'
        JOBS[job_id]['error'] = str(e)


@app.post("/train", response_model=TrainingResponse)
async def train_model(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_column: str = None,
    use_rl: bool = True
):
    """
    Train new model
    
    Upload a CSV file and specify target column.
    Returns job_id for tracking progress.
    
    Example:
    ```
    POST /train
    Form data:
        file: data.csv
        target_column: "target"
        use_rl: true
    ```
    """
    if not target_column:
        raise HTTPException(status_code=400, detail="target_column is required")
    
    # Save uploaded file
    job_id = str(uuid.uuid4())
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(exist_ok=True)
    data_path = job_dir / "uploaded_data.csv"
    
    with open(data_path, 'wb') as f:
        content = await file.read()
        f.write(content)
    
    # Initialize job
    JOBS[job_id] = {
        'job_id': job_id,
        'status': 'queued',
        'progress': 0,
        'created': datetime.now().isoformat()
    }
    
    # Start background training
    background_tasks.add_task(
        run_training_job,
        job_id=job_id,
        data_path=str(data_path),
        target_col=target_column,
        use_rl=use_rl,
        insights=None
    )
    
    return TrainingResponse(
        job_id=job_id,
        status='queued',
        message=f"Training job started. Check status at /jobs/{job_id}"
    )


@app.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """Get training job status"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return JobStatus(**JOBS[job_id])


# ==================== Model Management ====================

@app.get("/models/{job_id}/download")
async def download_model(job_id: str):
    """Download trained model"""
    model_path = OUTPUT_DIR / job_id / "best_model.pkl"
    
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model not found")
    
    return FileResponse(
        path=model_path,
        filename=f"model_{job_id}.pkl",
        media_type='application/octet-stream'
    )


@app.get("/models/{job_id}/report")
async def get_model_report(job_id: str):
    """Get model evaluation report"""
    report_path = OUTPUT_DIR / job_id / "evaluation_report.json"
    
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    return JSONResponse(content=report)


@app.get("/models/{job_id}/explanations")
async def get_explanations(job_id: str):
    """List explanation artifacts"""
    exp_dir = OUTPUT_DIR / job_id / "explanations"
    
    if not exp_dir.exists():
        raise HTTPException(status_code=404, detail="Explanations not found")
    
    files = list(exp_dir.glob("*.png")) + list(exp_dir.glob("*.json"))
    
    return {
        "job_id": job_id,
        "explanations": [
            {
                "filename": f.name,
                "path": str(f),
                "size_kb": f.stat().st_size / 1024,
                "download_url": f"/models/{job_id}/explanations/{f.name}"
            }
            for f in files
        ]
    }


@app.get("/models/{job_id}/explanations/{filename}")
async def download_explanation(job_id: str, filename: str):
    """Download explanation file"""
    file_path = OUTPUT_DIR / job_id / "explanations" / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(path=file_path)


# ==================== Meta-Learning Endpoints ====================

@app.get("/similar-runs")
async def find_similar_runs(n_rows: int, n_cols: int, problem_type: str, top_k: int = 5):
    """
    Find similar AutoML runs based on dataset profile
    
    Example:
    ```
    GET /similar-runs?n_rows=5000&n_cols=20&problem_type=classification&top_k=5
    ```
    """
    qdrant = get_qdrant()
    if not qdrant:
        raise HTTPException(status_code=503, detail="Qdrant not available")
    
    try:
        profile = {
            'n_rows': n_rows,
            'n_cols': n_cols,
            'problem_type': problem_type
        }
        
        similar = qdrant.find_similar_automl_runs(profile, top_k=top_k)
        
        return {
            "query_profile": profile,
            "similar_runs": similar,
            "count": len(similar)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get("/feature-strategies")
async def find_feature_strategies(n_rows: int, n_cols: int, top_k: int = 3):
    """
    Find successful feature engineering strategies
    
    Example:
    ```
    GET /feature-strategies?n_rows=5000&n_cols=20&top_k=3
    ```
    """
    qdrant = get_qdrant()
    if not qdrant:
        raise HTTPException(status_code=503, detail="Qdrant not available")
    
    try:
        profile = {
            'n_rows': n_rows,
            'n_cols': n_cols
        }
        
        strategies = qdrant.find_similar_feature_strategies(profile, top_k=top_k)
        
        return {
            "query_profile": profile,
            "strategies": strategies,
            "count": len(strategies)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


# ==================== Monitoring Endpoints ====================

@app.get("/metrics")
async def get_metrics():
    """Get API metrics"""
    qdrant = get_qdrant()
    
    return {
        "total_jobs": len(JOBS),
        "completed_jobs": sum(1 for j in JOBS.values() if j['status'] == 'completed'),
        "failed_jobs": sum(1 for j in JOBS.values() if j['status'] == 'failed'),
        "models_cached": len(MODELS),
        "qdrant_health": qdrant.health_check() if qdrant else {"status": "unavailable"}
    }

# ==================== Pipeline Execution ====================

class PipelineResponse(BaseModel):
    """Response from pipeline execution."""
    mode: str
    status: str
    output_dir: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    result: Optional[Dict[str, Any]] = None


@app.post("/run-pipeline", response_model=PipelineResponse)
async def run_pipeline_endpoint(
    file: UploadFile = File(..., description="CSV dataset"),
    target_column: str = "target",
    mode: str = "v1",
):
    """
    Execute ML pipeline on uploaded CSV.

    Modes:
    - v1: Legacy AutonomousExecutor (direct pipeline execution)
    - v2: Supervised execution (IntentParser → ConfidenceValidator → SupervisorRouter)

    v2 does NOT replace v1. v2 orchestrates v1 modules through tool wrappers.
    """
    if mode not in ("v1", "v2"):
        raise HTTPException(status_code=400, detail="mode must be 'v1' or 'v2'")

    # Save uploaded file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    upload_path = OUTPUT_DIR / f"upload_{timestamp}.csv"
    contents = await file.read()
    upload_path.write_bytes(contents)

    try:
        from pipeline_router import run_pipeline

        result = run_pipeline(
            data_path=str(upload_path),
            target_column=target_column,
            mode=mode,
        )

        return PipelineResponse(
            mode=result.get("mode", mode),
            status=result.get("status", "completed"),
            output_dir=result.get("output_dir"),
            elapsed_seconds=result.get("elapsed_seconds"),
            result=result.get("result"),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {str(e)}")



if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
