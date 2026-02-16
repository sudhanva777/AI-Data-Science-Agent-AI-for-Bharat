"""
Structured task intent schema.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict


class TaskIntent(BaseModel):
    """Parsed user intent for a data science task."""

    task_type: str = Field(
        description="Type of task: automl, eda, data_quality, sql_query"
    )
    dataset_path: str = Field(description="Path to dataset")
    target_column: Optional[str] = Field(
        default=None, description="Target column for ML tasks"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score 0.0-1.0"
    )
    parameters: Dict = Field(
        default_factory=dict, description="Additional task parameters"
    )
