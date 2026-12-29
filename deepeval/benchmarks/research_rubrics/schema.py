from pydantic import BaseModel


class RubricVerdict(BaseModel):
    # Kept as free text on purpose: the benchmark normalises it and counts any
    # verdict it can't read, instead of failing schema validation silently.
    verdict: str
    reason: str = ""
