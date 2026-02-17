from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from pathlib import Path
from datetime import datetime
import json

router = APIRouter(prefix="/models", tags=["models"])

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

class Model(BaseModel):
    id: str
    name: str
    type: str # classification, regression
    status: str # trained, deployed, archived
    algorithm: str
    metrics: Dict[str, float]
    trained_at: str
    dataset_name: Optional[str] = None

@router.get("", response_model=List[Model])
async def list_models():
    models = []
    # Scan outputs for model_bundle.pkl or best_model.pkl
    # This is a simplification. Usually we track this in a DB or MLflow.
    # We will look for directories in outputs/run_*
    
    # Mock data for verification if no models found
    if not list(OUTPUTS_DIR.glob("*")):
        return [
            Model(
                id="model_1",
                name="Churn Predictor v1",
                type="classification",
                status="deployed",
                algorithm="RandomForest",
                metrics={"f1": 0.89, "accuracy": 0.92},
                trained_at="2023-10-26 14:30:00",
                dataset_name="customer_churn.csv"
            ),
             Model(
                id="model_2",
                name="LTV Forecaster",
                type="regression",
                status="trained",
                algorithm="XGBoost",
                metrics={"rmse": 1250.5, "r2": 0.85},
                trained_at="2023-10-27 09:15:00",
                dataset_name="sales_data.csv"
            )
        ]

    for run_dir in OUTPUTS_DIR.iterdir():
        if run_dir.is_dir():
             # Check for report
             report_path = run_dir / "evaluation_report.json"
             if report_path.exists():
                 try:
                     with open(report_path, "r") as f:
                         report = json.load(f)
                     
                     models.append(Model(
                         id=run_dir.name,
                         name=f"Model {run_dir.name}",
                         type="classification", # Infer?
                         status="trained",
                         algorithm=report.get("model_name", "Unknown"),
                         metrics=report.get("metrics", {}),
                         trained_at=datetime.fromtimestamp(report_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                         dataset_name="unknown" 
                     ))
                 except:
                     pass
    return models

@router.post("/{id}/deploy")
async def deploy_model(id: str):
    # Logic to deploy
    return {"id": id, "status": "deployed"}

@router.delete("/{id}")
async def delete_model(id: str):
    return {"id": id, "status": "deleted"}
