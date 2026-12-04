from typing import Annotated

from pydantic import AfterValidator, BaseModel


def _validate_score(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("Score must be between 0 and 1 inclusive.")
    return value


_UnitIntervalScore = Annotated[float, AfterValidator(_validate_score)]


class MCPPrimitivesScore(BaseModel):
    score: _UnitIntervalScore
    reason: str


class MCPArgsScore(BaseModel):
    score: _UnitIntervalScore
    reason: str
