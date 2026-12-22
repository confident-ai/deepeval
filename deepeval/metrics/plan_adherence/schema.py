from pydantic import BaseModel, field_validator
from typing import List, Dict, Literal


class AgentPlan(BaseModel):
    plan: List[str]


class PlanAdherenceScore(BaseModel):
    score: float
    reason: str

    @field_validator("score")
    @classmethod
    def _score_in_range(cls, value: float) -> float:
        # The prompt asks for a score from 0 to 1. Reject anything else
        # (e.g. 7.5 or 85) instead of passing it on as the metric score.
        if not 0 <= value <= 1:
            raise ValueError(f"score must be between 0 and 1, got {value}")
        return value
