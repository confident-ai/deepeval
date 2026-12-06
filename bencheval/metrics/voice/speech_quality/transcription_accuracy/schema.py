from typing import List

from pydantic import BaseModel

from bencheval.metrics.base_metric import YesNo


class TranscriptionAccuracyVerdict(BaseModel):
    verdict: YesNo
    reason: str


class Verdicts(BaseModel):
    verdicts: List[TranscriptionAccuracyVerdict]


class TranscriptionAccuracyScoreReason(BaseModel):
    reason: str
