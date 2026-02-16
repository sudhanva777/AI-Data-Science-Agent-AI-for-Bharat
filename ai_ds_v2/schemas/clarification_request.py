"""
Clarification request schema — when intent confidence is too low.
"""

from pydantic import BaseModel, Field
from typing import List
from ai_ds_v2.schemas.task_intent import TaskIntent


class ClarificationRequest(BaseModel):
    """Request for user clarification when confidence is too low."""

    original_input: str
    confidence: float
    questions: List[str]
    suggested_intent: TaskIntent
