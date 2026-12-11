from typing import Optional

from pydantic import BaseModel


class JudgeAction(BaseModel):
    """One step of the judge agent: call a tool, or give the verdict.

    ``arguments`` is a JSON object encoded as a string, so the schema stays
    usable with models whose structured output does not allow free-form
    objects."""

    thought: str
    tool: Optional[str] = None
    arguments: Optional[str] = None
    band: Optional[str] = None
    score: Optional[float] = None
    reason: Optional[str] = None
