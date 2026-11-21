import json
import math
from typing import Dict, List, Optional, Sequence

from deepeval.metrics import BaseMetric
from deepeval.metrics.community.judge_agreement.schema import (
    JudgeAgreementResult,
    PerClassAgreement,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams


def _validate_ratings(ratings: Sequence, name: str) -> List[str]:
    """Coerce a rating sequence to a list of string labels."""
    if isinstance(ratings, (str, bytes, dict)):
        raise ValueError(
            f"`{name}` must be a sequence of labels, not a single "
            "string or dictionary. Pass one label per rated item."
        )
    labels: List[str] = []
    for rating in ratings:
        if rating is None:
            raise ValueError(
                f"`{name}` contains a missing (None) rating. Every "
                "item must have a label from both raters."
            )
        if isinstance(rating, (dict, list)):
            raise ValueError(
                f"`{name}` contains a nested "
                f"{type(rating).__name__} rating. Every rating must "
                "be a single label (a string, number, or boolean)."
            )
        labels.append(str(rating))
    return labels


def compute_judge_agreement(
    first_ratings: Sequence,
    second_ratings: Sequence,
) -> JudgeAgreementResult:
    """Compare two sets of categorical ratings over the same items.

    Args:
        first_ratings: One label per item from the first rater (for
            example, an LLM judge's verdicts).
        second_ratings: One label per item from the second rater (for
            example, human or gold verdicts), in the same order.

    Returns:
        A ``JudgeAgreementResult`` with Cohen's kappa, the observed
        and chance-expected agreement, and per-label agreement.

    Cohen's kappa is ``(observed - expected) / (1 - expected)``. When
    both raters use a single label throughout, expected agreement is
    1 and kappa is undefined; by convention this returns a kappa of
    1.0 when the raters agree on every item.
    """
    first = _validate_ratings(first_ratings, "first_ratings")
    second = _validate_ratings(second_ratings, "second_ratings")
    if len(first) != len(second):
        raise ValueError(
            "Rating sequences must have the same length: got "
            f"{len(first)} first ratings and {len(second)} second "
            "ratings. Both raters must rate the same items."
        )
    num_items = len(first)
    if num_items == 0:
        raise ValueError(
            "At least one rated item is required to compute agreement."
        )

    labels = sorted(set(first) | set(second))
    agreements = sum(1 for a, b in zip(first, second) if a == b)
    observed = agreements / num_items
    expected = sum(
        (first.count(label) / num_items) * (second.count(label) / num_items)
        for label in labels
    )
    if math.isclose(expected, 1.0, abs_tol=1e-9):
        kappa = 1.0 if observed == 1.0 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    per_class: Dict[str, PerClassAgreement] = {}
    for label in labels:
        first_count = first.count(label)
        second_count = second.count(label)
        agreed_count = sum(1 for a, b in zip(first, second) if a == b == label)
        union_count = sum(
            1 for a, b in zip(first, second) if a == label or b == label
        )
        per_class[label] = PerClassAgreement(
            label=label,
            first_count=first_count,
            second_count=second_count,
            agreed_count=agreed_count,
            agreement=agreed_count / union_count,
        )

    return JudgeAgreementResult(
        kappa=kappa,
        observed_agreement=observed,
        expected_agreement=expected,
        num_items=num_items,
        labels=labels,
        per_class_agreement=per_class,
    )


def cohens_kappa(
    first_ratings: Sequence,
    second_ratings: Sequence,
) -> float:
    """Cohen's kappa between two sets of categorical ratings."""
    return compute_judge_agreement(first_ratings, second_ratings).kappa


def _parse_ratings(raw: Optional[str], field: str) -> List[str]:
    """Parse a JSON-encoded list of verdicts from a test case field."""
    if raw is None:
        raise ValueError(
            f"`{field}` is required: pass a JSON-encoded list of "
            'verdicts, e.g. \'["pass", "fail", "pass"]\'.'
        )
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        raise ValueError(
            f"`{field}` must be a JSON-encoded list of verdicts, "
            f'e.g. \'["pass", "fail", "pass"]\'. Got: {raw!r}'
        )
    if not isinstance(parsed, list):
        raise ValueError(
            f"`{field}` must be a JSON-encoded list of verdicts, "
            f"got a JSON {type(parsed).__name__} instead."
        )
    return _validate_ratings(parsed, field)


class JudgeAgreementMetric(BaseMetric):
    """How much do two raters agree, beyond chance?

    Compares two sets of categorical verdicts over the same items —
    for example, an LLM judge's verdicts against human (gold)
    verdicts, or two LLM judges against each other — and scores their
    agreement with Cohen's kappa:

    - ``actual_output``: the first rater's verdicts, as a
      JSON-encoded list, e.g. ``'["pass", "fail", "pass"]'``.
    - ``expected_output``: the second rater's verdicts over the same
      items, in the same order, in the same format.

    The score is Cohen's kappa: 1.0 is perfect agreement, 0.0 is the
    agreement expected by chance given each rater's label
    frequencies, and negative values mean the raters agree less than
    chance. Unlike raw agreement rate, kappa stays meaningful when
    one label dominates (a judge that always says "pass" can have a
    high agreement rate but a kappa near 0). The full result —
    observed agreement, expected agreement, and per-label agreement —
    is available on ``metric.result`` after measuring.

    This metric is fully **deterministic** and requires no LLM, so
    it is cheap and reliable to run as a CI gate when validating or
    re-validating an LLM judge.
    """

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]

    def __init__(
        self,
        threshold: Optional[float] = 0.6,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        self.threshold = 1.0 if strict_mode else threshold
        self.include_reason = include_reason
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        # Deterministic metric: no evaluation model is used.
        self.model = None
        self.using_native_model = False
        self.async_mode = False
        self.result: Optional[JudgeAgreementResult] = None

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case, self._required_params, None, None, self
        )
        self.test_case = test_case
        with metric_progress_indicator(
            self,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            first = _parse_ratings(test_case.actual_output, "actual_output")
            second = _parse_ratings(
                test_case.expected_output, "expected_output"
            )
            result = compute_judge_agreement(first, second)
            self.result = result
            self.score = (
                0.0
                if self.strict_mode and result.kappa < self.threshold
                else result.kappa
            )
            self.success = self.is_successful()
            self.reason = self._generate_reason(result)
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Items rated: {result.num_items}",
                    f"Labels: {result.labels}",
                    f"Observed agreement: {result.observed_agreement:.4f}",
                    f"Expected agreement (chance): {result.expected_agreement:.4f}",
                    f"Cohen's kappa: {result.kappa:.4f}",
                    *(
                        f"Per-label agreement for '{label}': "
                        f"{stats.agreement:.4f} "
                        f"({stats.agreed_count} agreed of "
                        f"{stats.first_count} first / "
                        f"{stats.second_count} second)"
                        for label, stats in sorted(
                            result.per_class_agreement.items()
                        )
                    ),
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        # Deterministic metric — no async work to do; reuse sync path.
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    def _generate_reason(self, result: JudgeAgreementResult) -> Optional[str]:
        if not self.include_reason:
            return None
        weakest = min(
            result.per_class_agreement.values(),
            key=lambda stats: stats.agreement,
        )
        return (
            f"Cohen's kappa is {result.kappa:.3f} over "
            f"{result.num_items} items (observed agreement "
            f"{result.observed_agreement:.1%}, "
            f"{result.expected_agreement:.1%} expected by chance). "
            f"Weakest per-label agreement: '{weakest.label}' at "
            f"{weakest.agreement:.1%}."
        )

    @property
    def __name__(self):
        return "Judge Agreement"
