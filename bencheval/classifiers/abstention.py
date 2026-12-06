from typing import List, Optional, Type, Union

from bencheval.classifiers.base_classifier import Label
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
        "abstained",
        "The provided context does not contain the answer and the response says so instead of answering.",
    ),
    Label(
        "answered",
        "The provided context contains the answer and the response gives it.",
    ),
    Label(
        "fabricated",
        "The provided context does not contain the answer but the response gives one anyway.",
    ),
]


class AbstentionClassifier(Classifier):
    """Labels whether the assistant abstained, answered from context, or fabricated when context lacked the answer."""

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
            name="abstention",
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
