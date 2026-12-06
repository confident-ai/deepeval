from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, List, Optional, Union

from pydantic import BaseModel

from bencheval.metrics.base_metric import PromptMixin
from bencheval.test_case import ConversationalTestCase, LLMTestCase

if TYPE_CHECKING:
    from bencheval.classifiers.classifier.config import (
        AgentProfile,
        EvidenceConfig,
        LabelDiscoveryConfig,
        ReviewConfig,
    )
    from bencheval.config.eval_mode import EvalMode
    from bencheval.semantic_layer.evaluator import EvaluatorInfo
    from bencheval.models import BenchEvalBaseLLM
    from bencheval.models.base_model import BenchEvalBaseSystemOneModel
    from bencheval.test_run.api import Classification


# Sentinel label the judge returns when none of the declared labels fit.
NONE_LABEL = "NONE"


class Label(BaseModel):
    """A label a classifier can assign. The description is the boundary for
    the label, the same way G-Eval criteria are the boundary for a score."""

    name: str
    description: Optional[str] = None

    def __init__(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs,
    ):
        if name is not None:
            kwargs["name"] = name
        if description is not None:
            kwargs["description"] = description
        super().__init__(**kwargs)

    # `print(classifier.labels)` should read as the list of label names a
    # test case can put in `expected_labels`, not as pydantic reprs, and
    # `"refused" in classifier.labels` should work.
    def __repr__(self) -> str:
        return repr(self.name)

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Label):
            return (
                self.name == other.name
                and self.description == other.description
            )
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.name, self.description))


def _normalize(label: str) -> str:
    return label.strip().lower()


class BaseClassifier(PromptMixin):
    """Classifier counterpart of ``BaseMetric``.

    A classifier assigns a test case one label from its declared labels, or
    several when ``multi_label`` is on; ``label`` is the first of them and
    ``classifications`` holds them all. It only produces a pass/fail verdict when the test case declares an
    expected label, or list of labels, for it
    (``test_case.expected_labels[classifier.name]``);
    otherwise ``success`` is ``None``, mirroring a metric with no threshold.
    """

    _template_feature = "classifiers"
    _template_attr = "classification_template"

    # What it measures and when to use it; see `bencheval.semantic_layer.evaluator`.
    evaluator_info: Optional[EvaluatorInfo] = None
    # The labels a built-in classifier uses when none are passed in, readable
    # without building an instance.
    default_labels: Optional[List[Label]] = None

    name: str
    labels: List[Label]
    description: Optional[str] = None
    label: Optional[str] = None
    classifications: Optional[List[Classification]] = None
    multi_label: bool = False
    max_content_chars: int = 100_000
    evidence_config: Optional[EvidenceConfig] = None
    review_config: Optional[ReviewConfig] = None
    label_discovery_config: Optional[LabelDiscoveryConfig] = None
    agent_profile: Optional[AgentProfile] = None
    reason: Optional[str] = None
    success: Optional[bool] = None
    evaluation_model: Optional[str] = None
    # Kept only so shared helpers written for metrics (e.g. the progress
    # indicator description) can read it. Classifiers have no strict mode.
    strict_mode: bool = False
    async_mode: bool = True
    include_reason: bool = True
    # When True the judge may decline to classify, surfaced as `label is None`
    # with no error. When False every response must receive a label.
    allow_none: bool = False
    error: Optional[str] = None
    evaluation_cost: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    skipped = False
    model: Optional[BenchEvalBaseLLM] = None
    using_native_model: Optional[bool] = None
    # System One (Jev); mirrors `BaseMetric`. See EXPERIMENTAL.md.
    eval_mode: Optional[EvalMode] = None
    decision_model: Optional[BenchEvalBaseSystemOneModel] = None
    confidence: Optional[float] = None
    system_one_fallback_reason: Optional[str] = None
    _system_one_outcomes: Optional[list] = None
    _system_one_disabled: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        from bencheval.tracing.internal import observe_methods

        observe_methods(cls)

    @abstractmethod
    def classify(
        self,
        test_case: Union[LLMTestCase, ConversationalTestCase],
        *args,
        **kwargs,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def a_classify(
        self,
        test_case: Union[LLMTestCase, ConversationalTestCase],
        *args,
        **kwargs,
    ) -> str:
        raise NotImplementedError(
            f"Async execution for {self.__class__.__name__} not supported yet. Please set 'async_mode' to 'False'."
        )

    def is_successful(
        self, expected_label: Optional[Union[str, List[str]]] = None
    ) -> Optional[bool]:
        """``expected_label`` is one label, which must be among the labels
        assigned, or a list, which must be exactly the labels assigned."""
        if expected_label is None:
            self.success = None
        elif self.error is not None:
            self.success = False
        else:
            assigned_labels = [c.label for c in self.classifications or []] or (
                [self.label] if self.label is not None else []
            )
            assigned = {_normalize(label) for label in assigned_labels}
            self.success = (
                assigned == {_normalize(label) for label in expected_label}
                if isinstance(expected_label, list)
                else _normalize(expected_label) in assigned
            )
        return self.success

    def copy(self) -> "BaseClassifier":
        """Return a fresh instance with the same configuration.

        Mirrors ``copy_metrics``: the executor evaluates test cases
        concurrently and each needs its own instance so per-case state
        (``label``, ``reason``, ``error``, cost) never bleeds across cases.
        Only the concrete class's own ``__init__`` parameters are replayed,
        so built-in classifiers with fixed labels reconstruct cleanly.
        """
        import inspect

        params = inspect.signature(type(self).__init__).parameters
        state = vars(self)
        kwargs = {
            name: state[name]
            for name, param in params.items()
            if name != "self"
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and name in state
        }
        return type(self)(**kwargs)

    @property
    def __name__(self):
        return self.name

    def _accrue_cost(self, cost: Optional[float]) -> None:
        effective = getattr(cost, "value", cost)
        if self.evaluation_cost is not None and effective is not None:
            self.evaluation_cost += effective
        else:
            self.evaluation_cost = None

    def _accrue_tokens(
        self,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
    ) -> None:
        if input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + input_tokens
        if output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + output_tokens
