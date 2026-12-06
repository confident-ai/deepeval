"""What an evaluator measures and when to use it, in a form agents can read.

An evaluator is a metric (returns a score) or a classifier (returns a label).
Each evaluator class sets ``evaluator_info``. Facts the class already holds
(score vs label, required test case fields, labels)
are read from the class by ``describe_evaluator`` instead of being repeated.
"""

import re
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Type

from pydantic import BaseModel, ConfigDict, Field


class EvaluatorOutput(str, Enum):
    SCORE = "score"
    CATEGORICAL = "categorical"


# TODO: more work is needed here. These values duplicate the eval mode types
# in `bencheval/config/eval_mode.py` (`EvalMode`, `ClassifierEvalModeName`,
# `CodeScoredEvalMode`) and `bencheval/config/voice_eval_mode.py`
# (`VoiceEvalMode`), and the per-family sets below (`_METRIC_EVAL_MODES`,
# `_VOICE_EVAL_MODES`, `_CLASSIFIER_EVAL_MODES`) are hard-coded copies of
# what those types allow. A mode added there is rejected here until this file
# is updated by hand. The combined enum should live with those types and the
# per-family sets should be built from them.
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


class EvaluatorModel(str, Enum):
    """A kind of model an eval mode needs configured to run."""

    LLM = "llm"
    DECISION_MODEL = "decision_model"
    AUDIO_DECISION_MODEL = "audio_decision_model"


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


class EvaluatorTarget(str, Enum):
    """What an evaluator judges."""

    SINGLE_TURN = "single_turn"
    MULTI_TURN = "multi_turn"
    TRAJECTORY = "trajectory"


TARGET_DESCRIPTIONS: Dict[EvaluatorTarget, str] = {
    EvaluatorTarget.SINGLE_TURN: "One input and its output.",
    EvaluatorTarget.MULTI_TURN: "A whole conversation.",
    EvaluatorTarget.TRAJECTORY: "An AI agent's full trace: its steps, tool calls and reasoning.",
}


class EvaluatorSystem(str, Enum):
    """A kind of AI application an evaluator is specific to."""

    AI_AGENT = "ai_agent"
    VOICE = "voice"
    RAG = "rag"
    MCP = "mcp"
    IMAGES = "images"


SYSTEM_DESCRIPTIONS: Dict[EvaluatorSystem, str] = {
    EvaluatorSystem.AI_AGENT: "AI agents that call tools or take several steps",
    EvaluatorSystem.VOICE: "voice agents",
    EvaluatorSystem.RAG: "RAG pipelines",
    EvaluatorSystem.MCP: "AI agents that use MCP servers",
    EvaluatorSystem.IMAGES: "applications that generate or edit images",
}


class EvaluatorConcern(str, Enum):
    """The one thing an evaluator checks. ``GENERAL_PURPOSE`` is for
    evaluators that check whatever criteria the user gives them."""

    RELEVANCE = "relevance"
    GROUNDING = "grounding"
    RETRIEVAL = "retrieval"
    CORRECTNESS = "correctness"
    INSTRUCTION_FOLLOWING = "instruction_following"
    MEMORY = "memory"
    TASK_SUCCESS = "task_success"
    PLANNING = "planning"
    TOOL_USE = "tool_use"
    EFFICIENCY = "efficiency"
    SAFETY = "safety"
    SECURITY = "security"
    POLICY = "policy"
    BEHAVIOR = "behavior"
    FORMAT = "format"
    IMAGE_QUALITY = "image_quality"
    AUDIO_QUALITY = "audio_quality"
    SPEECH_QUALITY = "speech_quality"
    PROSODY = "prosody"
    TIMING = "timing"
    RESPONSIVENESS = "responsiveness"
    GENERAL_PURPOSE = "general_purpose"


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
    systems: List[EvaluatorSystem] = Field(
        default_factory=list,
        description="The kinds of AI application it is specific to. Empty means general purpose.",
    )
    concern: EvaluatorConcern
    targets: Optional[List[EvaluatorTarget]] = Field(
        default=None,
        min_length=1,
        description="What it judges, most preferred first. Required for metrics; classifiers judge any target, so they leave it unset.",
    )
    eval_modes: List[EvaluatorEvalMode] = Field(
        min_length=1,
        description="The eval modes it supports. Order carries no meaning: the user picks the mode.",
    )
    eval_mode_notes: Dict[EvaluatorEvalMode, str] = Field(
        default_factory=dict,
        description="How a mode behaves for this evaluator, where the generic description of that mode would be wrong.",
    )
    eval_mode_models: Dict[EvaluatorEvalMode, List[EvaluatorModel]] = Field(
        default_factory=dict,
        description="The models a mode needs for this evaluator, where the generic rule in required_models would be wrong.",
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
    targets: List[EvaluatorTarget]
    required_params: List[str]
    reference_based: bool
    labels: Optional[List[LabelDescription]] = None


_REFERENCE_PARAMS = {"expected_output", "expected_tools", "expected_outcome"}


def _tool_name(class_name: str) -> str:
    stem = re.sub(r"(Metric|Classifier)$", "", class_name)
    # Keep acronyms whole: DAGMetric -> dag, MCPUseMetric -> mcp_use.
    return re.sub(
        r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", stem
    ).lower()


def _check_targets(
    evaluator_class: Type, info: "EvaluatorInfo", is_classifier: bool
) -> List[EvaluatorTarget]:
    """``info.targets``, checked against what the class itself says."""
    from bencheval.metrics.base_metric import BaseConversationalMetric

    name = evaluator_class.__name__
    if is_classifier:
        if info.targets is not None:
            raise ValueError(
                f"{name}: classifiers judge any target; leave targets unset."
            )
        return list(EvaluatorTarget)
    if info.targets is None:
        raise ValueError(f"{name}: metrics need targets.")

    targets = list(info.targets)
    if len(set(targets)) != len(targets):
        raise ValueError(f"{name}: targets repeat.")
    from bencheval.metrics.base_metric import BaseMetric

    conversational = issubclass(evaluator_class, BaseConversationalMetric)
    single = issubclass(evaluator_class, BaseMetric)
    if EvaluatorTarget.MULTI_TURN in targets and not conversational:
        raise ValueError(
            f"{name}: only conversational metrics target multi_turn."
        )
    if not single:
        if targets != [EvaluatorTarget.MULTI_TURN]:
            raise ValueError(
                f"{name}: conversational metrics target multi_turn only."
            )
        return targets
    if conversational and EvaluatorTarget.MULTI_TURN not in targets:
        raise ValueError(
            f"{name}: a metric on both bases must target multi_turn too."
        )
    # The trace is attached only to metrics that set requires_trace. Some
    # metrics make it a property of the instance, which cannot be read
    # without building one, so only a plain class-level flag is checked.
    requires_trace = getattr(evaluator_class, "requires_trace", False)
    if isinstance(requires_trace, bool) and requires_trace != (
        EvaluatorTarget.TRAJECTORY in targets
    ):
        raise ValueError(
            f"{name}: targets must include trajectory exactly when the class sets requires_trace."
        )
    return targets


def describe_evaluator(evaluator_class: Type) -> EvaluatorDescription:
    from bencheval.classifiers.base_classifier import BaseClassifier

    info: Optional[EvaluatorInfo] = getattr(
        evaluator_class, "evaluator_info", None
    )
    if info is None:
        raise ValueError(f"{evaluator_class.__name__} has no evaluator_info.")

    is_classifier = issubclass(evaluator_class, BaseClassifier)
    output = (
        EvaluatorOutput.CATEGORICAL if is_classifier else EvaluatorOutput.SCORE
    )
    from bencheval.metrics.voice.base_metric import BaseVoiceMetric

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
    stray_notes = [
        m.value for m in info.eval_mode_notes if m not in info.eval_modes
    ]
    if stray_notes:
        raise ValueError(
            f"{evaluator_class.__name__}: eval_mode_notes for modes it does not support: {stray_notes}."
        )
    stray_models = [
        m.value for m in info.eval_mode_models if m not in info.eval_modes
    ]
    if stray_models:
        raise ValueError(
            f"{evaluator_class.__name__}: eval_mode_models for modes it does not support: {stray_models}."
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

    targets = _check_targets(evaluator_class, info, is_classifier)

    return EvaluatorDescription(
        name=_tool_name(evaluator_class.__name__),
        class_name=evaluator_class.__name__,
        output=output,
        info=info,
        targets=targets,
        required_params=required,
        reference_based=bool(_REFERENCE_PARAMS & set(required)),
        labels=labels,
    )


def required_models(
    evaluator_class: Type, eval_mode: EvaluatorEvalMode
) -> FrozenSet[EvaluatorModel]:
    """The models that must be configured for ``evaluator_class`` to run in
    ``eval_mode``. An evaluator's ``eval_mode_models`` overrides the generic
    rule below."""
    from bencheval.metrics.voice.base_metric import BaseVoiceMetric

    info: Optional[EvaluatorInfo] = getattr(
        evaluator_class, "evaluator_info", None
    )
    if info is not None and eval_mode in info.eval_mode_models:
        return frozenset(info.eval_mode_models[eval_mode])

    M = EvaluatorModel
    if eval_mode is EvaluatorEvalMode.DETERMINISTIC:
        return frozenset()
    if eval_mode is EvaluatorEvalMode.LLM:
        return frozenset({M.LLM})
    if eval_mode is EvaluatorEvalMode.HYBRID:
        # Voice: a code detector flags, an audio decision model checks.
        # Otherwise: the LLM extracts, a decision model decides.
        if issubclass(evaluator_class, BaseVoiceMetric):
            return frozenset({M.AUDIO_DECISION_MODEL})
        return frozenset({M.LLM, M.DECISION_MODEL})
    return frozenset({M.DECISION_MODEL})  # system_one, decision_model


def list_evaluators() -> List[Type]:
    """Every exported metric and classifier class that has
    ``evaluator_info``, in name order."""
    import bencheval.classifiers as classifiers
    import bencheval.metrics as metrics

    found = {}
    for module in (metrics, classifiers):
        for name in getattr(module, "__all__", dir(module)):
            obj = getattr(module, name, None)
            # Base classes declare `evaluator_info = None`; skip them.
            if (
                isinstance(obj, type)
                and obj.__dict__.get("evaluator_info") is not None
            ):
                found[obj.__name__] = obj
    return [found[name] for name in sorted(found)]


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
    if EvaluatorTarget.SINGLE_TURN not in d.targets:
        raise NotImplementedError(
            f"{d.class_name}: only single-turn evaluators are supported."
        )

    applies_to = (
        ", ".join(SYSTEM_DESCRIPTIONS[x] for x in d.info.systems)
        if d.info.systems
        else "any AI application"
    )
    lines = [
        d.info.summary,
        "",
        f"Applies to: {applies_to}.",
        f"Checks: {d.info.concern.value}.",
        "",
        "Use when:",
    ]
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

    # The tool takes one input and its output, so that is what it evaluates
    # even when the evaluator could also judge a conversation or trace.
    single = EvaluatorTarget.SINGLE_TURN
    lines += ["", f"Evaluates: {single.value}: {TARGET_DESCRIPTIONS[single]}"]
    preferred = d.targets[0]
    if preferred is not single:
        lines.append(
            f"Preferred target: {preferred.value} ({TARGET_DESCRIPTIONS[preferred]}). "
            "This tool sends one input and output instead."
        )

    lines += ["", "Eval modes it supports (the user picks one):"]
    lines += [
        f"- {m.value}: {d.info.eval_mode_notes.get(m, EVAL_MODE_DESCRIPTIONS[m])}"
        for m in d.info.eval_modes
    ]

    if EvaluatorSystem.IMAGES in d.info.systems:
        raise NotImplementedError(
            f"{d.class_name}: image inputs are not supported yet."
        )
    if d.required_params:
        fields = d.required_params
    elif d.output is EvaluatorOutput.CATEGORICAL:
        # Classifiers read whichever fields are populated.
        fields = _CLASSIFIER_FIELDS
    else:
        raise NotImplementedError(
            f"{d.class_name}: declares no required fields on the class."
        )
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
