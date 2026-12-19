from typing import Optional

from deepeval.metrics.agent_judge.schema import AgentAction


class LabelAction(AgentAction):
    """A step whose verdict is one of the labels."""

    label: Optional[str] = None
