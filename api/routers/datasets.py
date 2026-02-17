from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Optional
import os
from pathlib import Path
import pandas as pd
from datetime import datetime

router = APIRouter(prefix="/datasets", tags=["datasets"])

DATASETS_DIR = Path("datasets")
DATASETS_DIR.mkdir(exist_ok=True)

class Dataset(BaseModel):
    id: str  # We'll use filename as ID for simplicity
    name: str
    rows: int
    columns: int
    size_mb: float
    uploaded_at: str
    status: str
    quality_score: Optional[int] = None
    missing_pct: Optional[float] = None

class DatasetSchema(BaseModel):
    name: str # Dataset name
    columns: List[dict] # { name, type, missing, unique }

@router.get("", response_model=List[Dataset])
async def list_datasets():
    datasets = []
    for file in DATASETS_DIR.glob("*.csv"):
        try:
            stats = file.stat()
            size_mb = stats.st_size / (1024 * 1024)
            # Basic metadata reading (optimized: don't read full file if possible, but here we might need partial)
            # For speed, maybe just read head?
            # df = pd.read_csv(file, nrows=1) # Just to check validity?
            # Actually, to get rows count, we need to read it. 
            # If large, this is slow. 
            # MOCKING rows/cols for speed if file is large?
            # Or caching metadata?
            
            # Let's read basic stats
            datasets.append(Dataset(
                id=file.name,
                name=file.stem,
                rows=0, # Placeholder or read line count
                columns=0, # Placeholder
                size_mb=round(size_mb, 2),
                uploaded_at=datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                status="ready",
                quality_score=95, # Mock
                missing_pct=0.0
            ))
        except Exception as e:
            print(f"Error reading {file}: {e}")
            
    # Also add dummy data if empty
    if not datasets:
         datasets.append(Dataset(
            id="dummy_data.csv",
            name="dummy_data",
            rows=150,
            columns=5,
            size_mb=0.01,
            uploaded_at="2023-10-27 10:00:00",
            status="ready",
            quality_score=100,
            missing_pct=0.0
        ))

    return datasets

@router.get("/{id}")
async def get_dataset(id: str):
    file_path = DATASETS_DIR / id
    if not file_path.exists():
        # Fallback for dummy
        if id == "dummy_data.csv":
             return Dataset(
                id="dummy_data.csv",
                name="dummy_data",
                rows=150,
                columns=5,
                size_mb=0.01,
                uploaded_at="2023-10-27 10:00:00",
                status="ready",
                quality_score=100,
                missing_pct=0.0
            )
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    stats = file_path.stat()
    return Dataset(
        id=file_path.name,
        name=file_path.stem,
        rows=0,
        columns=0,
        size_mb=round(stats.st_size / (1024 * 1024), 2),
        uploaded_at=datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        status="ready"
    )

@router.get("/{id}/schema")
async def get_schema(id: str):
    file_path = DATASETS_DIR / id
    if not file_path.exists():
         if id == "dummy_data.csv":
             return {
                 "name": "dummy_data",
                 "columns": [
                     {"name": "sepal_length", "type": "float", "missing": 0, "unique": 35},
                     {"name": "sepal_width", "type": "float", "missing": 0, "unique": 23},
                     {"name": "petal_length", "type": "float", "missing": 0, "unique": 43},
                     {"name": "petal_width", "type": "float", "missing": 0, "unique": 22},
                     {"name": "species", "type": "object", "missing": 0, "unique": 3},
                 ]
             }
         raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        df = pd.read_csv(file_path, nrows=100) # Read sample
        columns = []
        for col in df.columns:
            columns.append({
                "name": col,
                "type": str(df[col].dtype),
                "missing": int(df[col].isnull().sum()), # on sample
                "unique": int(df[col].nunique())
            })
        return {"name": file_path.stem, "columns": columns}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    file_path = DATASETS_DIR / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    return {"message": "File uploaded successfully", "filename": file.filename}

@router.delete("/{id}")
async def delete_dataset(id: str):
    file_path = DATASETS_DIR / id
    if file_path.exists():
        os.remove(file_path)
    return {"message": "Deleted"}
