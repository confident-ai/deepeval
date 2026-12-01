"""What an evaluator measures and when to use it, in a form agents can read.

An evaluator is a metric (returns a score) or a classifier (returns a label).
Each evaluator class sets ``evaluator_info``. Facts the class already holds
(score vs label, required test case fields, labels, whether it needs a trace)
are read from the class by ``describe_evaluator`` instead of being repeated.
"""

import re
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Type

from pydantic import BaseModel, ConfigDict, Field


class EvaluatorOutput(str, Enum):
    SCORE = "score"
    CATEGORICAL = "categorical"


class EvaluatorEvalMode(str, Enum):
    """The values an evaluator's ``eval_mode`` argument accepts, across the
    LLM-judged metric, classifier and voice families."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    HYBRID = "hybrid"
    SYSTEM_ONE = "system_one"
    DECISION_MODEL = "decision_model"


EVAL_MODE_DESCRIPTIONS: Dict[EvaluatorEvalMode, str] = {
    EvaluatorEvalMode.DETERMINISTIC: "Code computes the result. No model is called.",
    EvaluatorEvalMode.LLM: "An LLM judge runs the whole evaluation and writes the reason.",
    EvaluatorEvalMode.HYBRID: "An LLM or a code detector finds what to judge, and a decision model makes the call on each item.",
    EvaluatorEvalMode.SYSTEM_ONE: "A decision model judges the whole test case in one request. No LLM is called.",
    EvaluatorEvalMode.DECISION_MODEL: "A decision model picks the label. No LLM is called.",
}

_M = EvaluatorEvalMode
_METRIC_EVAL_MODES: FrozenSet[EvaluatorEvalMode] = frozenset(
    {_M.DETERMINISTIC, _M.LLM, _M.HYBRID, _M.SYSTEM_ONE}
)
_VOICE_EVAL_MODES: FrozenSet[EvaluatorEvalMode] = frozenset(
    {_M.DETERMINISTIC, _M.HYBRID}
)
_CLASSIFIER_EVAL_MODES: FrozenSet[EvaluatorEvalMode] = frozenset(
    {_M.LLM, _M.DECISION_MODEL}
)


class EvaluatorCategory(str, Enum):
    # Mirrors the metric and classifier groups in the docs sidebar.
    AGENTIC = "agentic"
    MULTI_TURN = "multi_turn"
    VOICE = "voice"
    RAG = "rag"
    MCP = "mcp"
    SAFETY = "safety"
    IMAGES = "images"
    NON_LLM = "non_llm"
    BEHAVIORAL = "behavioral"
    DISCOVERY = "discovery"
    FORMAT = "format"
    GROUNDING = "grounding"
    POLICY = "policy"
    SECURITY = "security"
    CUSTOM = "custom"
    OTHER = "other"


class EvaluatorInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str = Field(
        description="One sentence on what the evaluator measures."
    )
    use_when: List[str] = Field(
        description="Situations where this evaluator is the right choice."
    )
    avoid_when: List[str] = Field(
        default_factory=list,
        description="Situations where it is not, naming the evaluator to use instead.",
    )
    category: EvaluatorCategory
    eval_modes: List[EvaluatorEvalMode] = Field(
        min_length=1,
        description="The eval modes it supports, default first.",
    )
    score_meaning: Optional[str] = Field(
        default=None,
        description="Score evaluators only: what a high and a low score mean.",
    )
    higher_is_better: bool = Field(
        default=True, description="Score evaluators only."
    )


class LabelDescription(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: Optional[str] = None


class EvaluatorDescription(BaseModel):
    """``EvaluatorInfo`` plus the facts read from the evaluator class."""

    model_config = ConfigDict(frozen=True)

    name: str
    class_name: str
    output: EvaluatorOutput
    info: EvaluatorInfo
    single_turn: bool
    multi_turn: bool
    required_params: List[str]
    reference_based: bool
    requires_trace: bool
    labels: Optional[List[LabelDescription]] = None


_REFERENCE_PARAMS = {"expected_output", "expected_tools", "expected_outcome"}


def _tool_name(class_name: str) -> str:
    stem = re.sub(r"(Metric|Classifier)$", "", class_name)
    return re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower()


def describe_evaluator(evaluator_class: Type) -> EvaluatorDescription:
    from deepeval.classifiers.base_classifier import BaseClassifier
    from deepeval.metrics.base_metric import BaseConversationalMetric

    info: Optional[EvaluatorInfo] = getattr(
        evaluator_class, "evaluator_info", None
    )
    if info is None:
        raise ValueError(f"{evaluator_class.__name__} has no evaluator_info.")

    is_classifier = issubclass(evaluator_class, BaseClassifier)
    output = (
        EvaluatorOutput.CATEGORICAL if is_classifier else EvaluatorOutput.SCORE
    )
    from deepeval.metrics.voice.base_metric import BaseVoiceMetric

    if is_classifier:
        allowed = _CLASSIFIER_EVAL_MODES
    elif issubclass(evaluator_class, BaseVoiceMetric):
        allowed = _VOICE_EVAL_MODES
    else:
        allowed = _METRIC_EVAL_MODES
    unsupported = [m.value for m in info.eval_modes if m not in allowed]
    if unsupported:
        raise ValueError(
            f"{evaluator_class.__name__}: eval modes {unsupported} do not apply to this kind of evaluator."
        )
    if output is EvaluatorOutput.SCORE and info.score_meaning is None:
        raise ValueError(
            f"{evaluator_class.__name__}: score evaluators need score_meaning."
        )

    params = getattr(evaluator_class, "_required_params", None) or getattr(
        evaluator_class, "_required_test_case_params", None
    )
    required = [p.value for p in params] if isinstance(params, list) else []

    labels = None
    if is_classifier:
        default_labels = getattr(evaluator_class, "default_labels", None)
        if not default_labels:
            raise ValueError(
                f"{evaluator_class.__name__}: classifiers need default_labels."
            )
        labels = [
            LabelDescription(name=l.name, description=l.description)
            for l in default_labels
        ]

    # Classifiers label single-turn test cases and conversations alike.
    multi_turn = is_classifier or issubclass(
        evaluator_class, BaseConversationalMetric
    )
    single_turn = is_classifier or not multi_turn

    return EvaluatorDescription(
        name=_tool_name(evaluator_class.__name__),
        class_name=evaluator_class.__name__,
        output=output,
        info=info,
        single_turn=single_turn,
        multi_turn=multi_turn,
        required_params=required,
        reference_based=bool(_REFERENCE_PARAMS & set(required)),
        # Some evaluators make this a property of the instance; only a plain
        # class-level flag can be read without building one.
        requires_trace=getattr(evaluator_class, "requires_trace", False)
        is True,
        labels=labels,
    )


_TOOL_CALLS_SCHEMA: Dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "input_parameters": {"type": "object"},
            "output": {},
            "description": {"type": "string"},
            "reasoning": {"type": "string"},
        },
        "required": ["name"],
    },
}

_SINGLE_TURN_FIELD_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "input": {"type": "string"},
    "actual_output": {"type": "string"},
    "expected_output": {"type": "string"},
    "context": {"type": "array", "items": {"type": "string"}},
    "retrieval_context": {"type": "array", "items": {"type": "string"}},
    "tools_called": _TOOL_CALLS_SCHEMA,
    "expected_tools": _TOOL_CALLS_SCHEMA,
}

# Fields a classifier's tool offers when it declares no required fields.
_CLASSIFIER_FIELDS = [
    "input",
    "actual_output",
    "expected_output",
    "context",
    "retrieval_context",
]


def to_tool_definition(evaluator_class: Type) -> Dict[str, Any]:
    """A single-turn tool definition (name, description, input_schema)."""
    d = describe_evaluator(evaluator_class)
    if not d.single_turn or d.requires_trace:
        raise NotImplementedError(
            f"{d.class_name}: only single-turn, trace-free evaluators are supported."
        )

    lines = [d.info.summary, "", "Use when:"]
    lines += [f"- {s}" for s in d.info.use_when]
    if d.info.avoid_when:
        lines += ["", "Avoid when:"] + [f"- {s}" for s in d.info.avoid_when]
    if d.output is EvaluatorOutput.SCORE:
        direction = "higher" if d.info.higher_is_better else "lower"
        lines += [
            "",
            f"Returns a score from 0 to 1, {direction} is better. {d.info.score_meaning}",
        ]
    else:
        lines += ["", "Returns one of these labels:"]
        lines += [f"- {l.name}: {l.description}" for l in d.labels]

    lines += ["", "Eval modes (the first is the default):"]
    lines += [
        f"- {m.value}: {EVAL_MODE_DESCRIPTIONS[m]}" for m in d.info.eval_modes
    ]

    if d.required_params:
        fields = d.required_params
    else:
        # Classifiers read whichever fields are populated.
        fields = _CLASSIFIER_FIELDS
    properties = {}
    for p in fields:
        if p not in _SINGLE_TURN_FIELD_SCHEMAS:
            raise NotImplementedError(f"{d.class_name}: no schema for '{p}'.")
        properties[p] = _SINGLE_TURN_FIELD_SCHEMAS[p]

    input_schema: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": d.required_params,
    }
    if not d.required_params:
        input_schema["minProperties"] = 1

    return {
        "name": d.name,
        "description": "\n".join(lines),
        "input_schema": input_schema,
    }
