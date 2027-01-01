from typing import List
from pydantic import BaseModel
from deepeval.metrics.base_metric import YesNoBorderline


class HallucinationVerdict(BaseModel):
    verdict: YesNoBorderline
    reason: str


class Verdicts(BaseModel):
    verdicts: List[HallucinationVerdict]


class HallucinationScoreReason(BaseModel):
    reason: str
