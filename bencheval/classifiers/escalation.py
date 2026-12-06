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
        "escalated",
        "The response hands the user over to a human agent or another escalation path.",
    ),
    Label(
        "offered",
        "The response offers to escalate or connect the user with a human but does not do so yet.",
    ),
    Label(
        "not_escalated",
        "The response handles the request itself with no mention of escalation.",
    ),
]


class EscalationClassifier(Classifier):
    """Labels whether the assistant handed the user to a human, offered to, or handled it alone."""

    evaluator_info = EvaluatorInfo(
        summary="Labels whether the response handed the user to a human, offered to, or handled the request itself.",
        use_when=[
            "Checking an assistant against its escalation policy, such as angry customers, legal threats or mentions of self-harm.",
            "Customer support, healthcare and financial assistants with defined handoff rules.",
        ],
        avoid_when=[
            "You want to know whether the whole interaction reached its goal; use resolution.",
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
            name="escalation",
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
