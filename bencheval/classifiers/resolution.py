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
        "resolved",
        "By the end of the interaction the user's goal is fully achieved.",
    ),
    Label(
        "unresolved",
        "By the end of the interaction the user's goal is not achieved and has not been handed over.",
    ),
    Label(
        "handed_over",
        "The interaction ends with the user handed over to a human or another channel instead of being resolved.",
    ),
]


class ResolutionClassifier(Classifier):
    """Labels whether an interaction, single reply or whole conversation, reached its expected end state."""

    evaluator_info = EvaluatorInfo(
        summary="Labels whether the interaction reached its expected end state, was left unresolved, or was handed over.",
        use_when=[
            "End-to-end testing of a conversation where the outcome matters more than any single turn.",
            "Multi-turn test cases with a scenario, and optionally an expected_outcome, describing success.",
        ],
        avoid_when=[
            "You want a 0 to 1 score for how fully the user's intentions were met; use conversation_completeness.",
            "You only care whether the user was handed to a human; use escalation.",
        ],
        concern=EvaluatorConcern.TASK_SUCCESS,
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
            name="resolution",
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
