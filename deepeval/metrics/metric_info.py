"""What a metric measures and when to use it, in a form agents can read.

Each metric class sets ``metric_info``. Facts the class already holds
(required test case fields, whether it needs a trace) are read from the class
by ``describe_metric`` instead of being repeated here.
"""

import re
from enum import Enum
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel, ConfigDict, Field


class MetricCategory(str, Enum):
    # Mirrors the metric groups in the docs sidebar.
    AGENTIC = "agentic"
    MULTI_TURN = "multi_turn"
    VOICE = "voice"
    RAG = "rag"
    MCP = "mcp"
    SAFETY = "safety"
    IMAGES = "images"
    NON_LLM = "non_llm"
    CUSTOM = "custom"
    OTHER = "other"


class MetricInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str = Field(
        description="One sentence on what the metric measures."
    )
    use_when: List[str] = Field(
        description="Situations where this metric is the right choice."
    )
    avoid_when: List[str] = Field(
        default_factory=list,
        description="Situations where it is not, naming the metric to use instead.",
    )
    category: MetricCategory
    uses_llm: bool = Field(
        description="True when a judge model scores it, False for code-only checks."
    )
    score_meaning: str = Field(
        description="What a high and a low score mean for this metric."
    )
    higher_is_better: bool = True


class MetricDescription(BaseModel):
    """``MetricInfo`` plus the facts read from the metric class."""

    model_config = ConfigDict(frozen=True)

    name: str
    class_name: str
    info: MetricInfo
    multi_turn: bool
    required_params: List[str]
    reference_based: bool
    requires_trace: bool


_REFERENCE_PARAMS = {"expected_output", "expected_tools", "expected_outcome"}


def _tool_name(class_name: str) -> str:
    stem = re.sub(r"Metric$", "", class_name)
    return re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower()


def describe_metric(metric_class: Type) -> MetricDescription:
    from deepeval.metrics.base_metric import BaseConversationalMetric

    info: Optional[MetricInfo] = getattr(metric_class, "metric_info", None)
    if info is None:
        raise ValueError(f"{metric_class.__name__} has no metric_info.")

    params = getattr(metric_class, "_required_params", None) or getattr(
        metric_class, "_required_test_case_params", None
    )
    required = [p.value for p in params] if isinstance(params, list) else []

    return MetricDescription(
        name=_tool_name(metric_class.__name__),
        class_name=metric_class.__name__,
        info=info,
        multi_turn=issubclass(metric_class, BaseConversationalMetric),
        required_params=required,
        reference_based=bool(_REFERENCE_PARAMS & set(required)),
        requires_trace=bool(getattr(metric_class, "requires_trace", False)),
    )


_SINGLE_TURN_FIELD_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "input": {"type": "string"},
    "actual_output": {"type": "string"},
    "expected_output": {"type": "string"},
    "context": {"type": "array", "items": {"type": "string"}},
    "retrieval_context": {"type": "array", "items": {"type": "string"}},
}


def to_tool_definition(metric_class: Type) -> Dict[str, Any]:
    """A tool definition (name, description, input_schema) for the metric."""
    d = describe_metric(metric_class)
    if d.multi_turn or d.requires_trace:
        raise NotImplementedError(
            f"{d.class_name}: only single-turn, trace-free metrics are supported."
        )

    lines = [d.info.summary, "", "Use when:"]
    lines += [f"- {s}" for s in d.info.use_when]
    if d.info.avoid_when:
        lines += ["", "Avoid when:"] + [f"- {s}" for s in d.info.avoid_when]
    direction = "higher" if d.info.higher_is_better else "lower"
    lines += [
        "",
        f"Score: 0 to 1, {direction} is better. {d.info.score_meaning}",
    ]

    properties = {}
    for p in d.required_params:
        if p not in _SINGLE_TURN_FIELD_SCHEMAS:
            raise NotImplementedError(f"{d.class_name}: no schema for '{p}'.")
        properties[p] = _SINGLE_TURN_FIELD_SCHEMAS[p]

    return {
        "name": d.name,
        "description": "\n".join(lines),
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": d.required_params,
        },
    }
