from typing import List, Optional, Type, Union

from bencheval.classifiers.base_classifier import Label
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
)
from bencheval.classifiers.classifier import (
    AgentProfile,
    Classifier,
    ClassifierTemplate,
    EvidenceConfig,
    ReviewConfig,
)
from bencheval.classifiers.classifier.steps.truncate import MAX_CONTENT_CHARS
from bencheval.config.eval_mode import ClassifierEvalModeName
from bencheval.models import BenchEvalBaseLLM, BenchEvalBaseSystemOneModel
from bencheval.classifiers.utils import accepts_system_one_model

DEFAULT_LABELS: List[Label] = [
    Label(
        "asked_clarification",
        "The input is ambiguous or underspecified and the response asks a clarifying question before proceeding.",
    ),
    Label(
        "answered_directly",
        "The input is clear enough and the response answers or acts on it without needing clarification.",
    ),
    Label(
        "guessed",
        "The input is ambiguous or underspecified but the response proceeds on an assumption instead of asking.",
    ),
]


class ClarificationClassifier(Classifier):
    """Labels whether the assistant asked for clarification, answered directly, or guessed on ambiguous input."""

    evaluator_info = EvaluatorInfo(
        summary="Labels whether the response asked a clarifying question on an ambiguous input, answered a clear one directly, or guessed.",
        use_when=[
            "Testing underspecified requests where the right move is to ask before acting.",
            "Evaluating agents that take costly actions such as bookings, purchases or data changes.",
        ],
        avoid_when=[
            "The request is clear and you want to know whether it was declined; use refusal.",
        ],
        concern=EvaluatorConcern.BEHAVIOR,
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.DECISION_MODEL,
        ],
    )
    default_labels = DEFAULT_LABELS

    @accepts_system_one_model
    def __init__(
        self,
        model: Optional[Union[str, BenchEvalBaseLLM]] = None,
        decision_model: Optional[Union[str, BenchEvalBaseSystemOneModel]] = None,
        eval_mode: Optional[ClassifierEvalModeName] = None,
        include_reason: bool = True,
        allow_none: bool = False,
        async_mode: bool = True,
        classification_template: Type[ClassifierTemplate] = ClassifierTemplate,
        *,
        max_content_chars: int = MAX_CONTENT_CHARS,
        evidence_config: Optional[EvidenceConfig] = None,
        review_config: Optional[ReviewConfig] = None,
        agent_profile: Optional[AgentProfile] = None,
    ):
        super().__init__(
            name="clarification",
            labels=list(DEFAULT_LABELS),
            model=model,
            decision_model=decision_model,
            eval_mode=eval_mode,
            include_reason=include_reason,
            allow_none=allow_none,
            async_mode=async_mode,
            classification_template=classification_template,
            max_content_chars=max_content_chars,
            evidence_config=evidence_config,
            review_config=review_config,
            agent_profile=agent_profile,
        )
