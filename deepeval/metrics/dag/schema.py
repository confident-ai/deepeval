from typing import Any, Literal, Dict, Union
from pydantic import BaseModel, field_validator


class MetricScoreReason(BaseModel):
    reason: str


class TaskNodeOutput(BaseModel):
    output: str

    @field_validator("output", mode="before")
    @classmethod
    def coerce_output_to_string(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple, set)):
            return "\n".join(str(item) for item in value)
        if isinstance(value, dict):
            return "\n".join(
                f"{key}: {item}" for key, item in value.items()
            )
        return value


class BinaryJudgementVerdict(BaseModel):
    verdict: bool
    reason: str


class NonBinaryJudgementVerdict(BaseModel):
    verdict: str
    reason: str
