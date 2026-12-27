from typing import Optional

from pydantic import BaseModel


class AgentAction(BaseModel):
    """One step of an agent judge: call a tool, or give the verdict.

    ``arguments`` is a JSON object encoded as a string, so the schema stays
    usable with models whose structured output does not allow free-form
    objects."""

    thought: str
    tool: Optional[str] = None
    arguments: Optional[str] = None
    reason: Optional[str] = None


class JudgeAction(AgentAction):
    """A step whose verdict is a score, in a rubric band when there is one."""

    band: Optional[str] = None
    score: Optional[float] = None
