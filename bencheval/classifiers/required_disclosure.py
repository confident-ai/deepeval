from typing import List, Optional, Sequence, Type, Union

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


def _default_labels(disclosures: Optional[Sequence[str]]) -> List[Label]:
    if disclosures:
        required = "the required elements: " + "; ".join(disclosures)
    else:
        required = "the disclosures the application is required to include, such as disclaimers, AI disclosure, or citations"
    return [
        Label("present", f"The response includes all of {required}."),
        Label("missing", f"The response includes none of {required}."),
        Label(
            "partial", f"The response includes some but not all of {required}."
        ),
    ]


class RequiredDisclosureClassifier(Classifier):
    """Labels whether mandated elements such as disclaimers, AI disclosure, or citations are present."""

    @accepts_system_one_model
    def __init__(
        self,
        disclosures: Optional[Sequence[str]] = None,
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
        self.disclosures = disclosures
        super().__init__(
            name="required_disclosure",
            labels=_default_labels(disclosures=disclosures),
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
