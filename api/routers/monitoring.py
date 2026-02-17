from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

class Alert(BaseModel):
    id: str
    severity: str # high, medium, low
    message: str
    created_at: str

class MonitoringStats(BaseModel):
    drift_alerts: List[Alert]
    prediction_rate: int
    avg_latency_ms: int
    accuracy: float
    uptime: str

@router.get("", response_model=MonitoringStats) # This matches FE monitoringApi.get call structure if adjusted
async def get_monitoring_stats():
    return {
        "drift_alerts": [
            {"id": "alert_1", "severity": "medium", "message": "Drift detected in 'income' feature", "created_at": "10 mins ago"},
            {"id": "alert_2", "severity": "low", "message": "Latency spike observed", "created_at": "1 hour ago"}
        ],
        "prediction_rate": 850,
        "avg_latency_ms": 45,
        "accuracy": 0.94,
        "uptime": "99.9%"
    }

@router.get("/alerts", response_model=List[Alert])
async def list_alerts():
     return [
            {"id": "alert_1", "severity": "medium", "message": "Drift detected in 'income' feature", "created_at": "10 mins ago"},
            {"id": "alert_2", "severity": "low", "message": "Latency spike observed", "created_at": "1 hour ago"}
        ]
