import json
import math
import numbers
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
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

_COMPOSITE_TYPES = (
    dict,
    list,
    tuple,
    set,
    frozenset,
    bytes,
    bytearray,
    memoryview,
)


def _real_is_nonfinite(value) -> bool:
    """True for a NaN or infinite real value, in its own type.

    The fallback widths are compared in their own type rather
    than converted through float(): conversion saturates a
    finite longdouble to infinity and overflows outright on a
    huge Fraction, so it would both falsely reject finite
    ratings and escape on them.
    """
    if isinstance(value, float):
        return not math.isfinite(value)
    if value != value:
        return True
    return bool(value == math.inf) or bool(value == -math.inf)


def _is_nonfinite_number(rating) -> bool:
    """True for a NaN or infinite rating in any numeric type.

    The check is scoped by type so legitimate labels are never
    affected. It covers Python floats (including NumPy float64, a
    float subclass), Decimal values (whose ``is_finite`` also
    covers signaling NaN), Python complex values, and the NumPy
    scalar widths, which register in the stdlib numbers tower.
    """
    if isinstance(rating, bool):
        return False
    if isinstance(rating, float):
        return not math.isfinite(rating)
    if isinstance(rating, Decimal):
        return not rating.is_finite()
    if isinstance(rating, complex):
        return _real_is_nonfinite(rating.real) or _real_is_nonfinite(
            rating.imag
        )
    if isinstance(rating, numbers.Real):
        return _real_is_nonfinite(rating)
    if isinstance(rating, numbers.Complex):
        return _real_is_nonfinite(rating.real) or _real_is_nonfinite(
            rating.imag
        )
    return False


def _is_missing_rating(rating) -> bool:
    """True for a missing sentinel that is not equal to itself.

    Covers the pandas and NumPy missing forms (pd.NA, pd.NaT, and
    NumPy datetime64 NaT) without importing either library: such a
    value either compares unequal to itself or its equality has no
    truth value at all. The scoring below compares ratings with
    ==, so a rating whose equality is not reflexive could never
    be scored soundly in any case.
    """
    try:
        # The comparison with itself is the test: a missing
        # sentinel is exactly a value not equal to itself, and
        # any exception out of the comparison means its equality
        # has no usable truth value either.
        return bool(rating != rating)  # noqa: PLR0124
    except Exception:  # noqa: BLE001
        return True


def _finite_decimal_label(value: Fraction) -> Optional[str]:
    """Return the finite decimal spelling of a fraction.

    A fraction has a finite decimal expansion exactly when its
    denominator, in lowest terms, has no prime factor other than
    2 and 5. The spelling is built with integer arithmetic only,
    so it stays exact at any magnitude. A fraction with no
    finite expansion returns None.
    """
    denominator = value.denominator
    twos = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    fives = 0
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        return None
    places = max(twos, fives)
    scaled = value.numerator * 2 ** (places - twos) * 5 ** (places - fives)
    digits = str(abs(scaled)).rjust(places + 1, "0")
    if places:
        digits = digits[:-places] + "." + digits[-places:]
    if scaled < 0:
        return "-" + digits
    return digits


def _real_value_label(rating) -> str:
    """Return the label for a real rating that is not a whole number.

    The label follows the exact value. A value that a float
    spells exactly keeps the float spelling, so Fraction(1, 2)
    and 0.5 are one label. Any other fraction with a finite
    decimal expansion prints as that decimal, so Fraction(1, 10)
    and Decimal('0.1') are one label. A value with no finite
    decimal spelling keeps the str() spelling it has always had.
    """
    try:
        as_float = float(rating)
    except (OverflowError, ValueError):
        as_float = None
    if as_float is not None and rating == as_float:
        return str(as_float)
    try:
        exact = Fraction(rating)
    except (TypeError, ValueError, OverflowError):
        return str(rating)
    label = _finite_decimal_label(exact)
    if label is not None:
        return label
    return str(rating)


def _decimal_label(value: Decimal) -> str:
    """Exact decimal spelling of a Decimal, independent of context.

    ``Decimal.normalize()`` rounds to the caller's context
    precision, so under a low precision two distinct values can
    normalize to the same spelling (for example, with precision
    6, ``Decimal('0.1234561')`` and ``Decimal('0.1234562')``
    both become ``"0.123456"``). Normalizing under a local
    context wide enough to hold every significant digit keeps
    the spelling exact, and formatting with ``"f"`` never
    rounds. Trailing zeros are still stripped, so ``1.50`` and
    ``1.5`` stay one label.
    """
    digits = len(value.as_tuple().digits)
    with localcontext() as ctx:
        if ctx.prec < digits:
            ctx.prec = digits
        return format(value.normalize(), "f")


def _canonical_label(rating) -> str:
    """Return the string label a rating is scored under.

    Numbers are labelled by value, so two spellings of the same
    number (1 and 1.0, -0.0 and 0, Decimal('1E+2') and 100,
    Fraction(1, 2) and 0.5) are one label; integral numbers
    print without a fractional part. Every other rating keeps
    the str() spelling it has always had.
    """
    if isinstance(rating, bool):
        return str(rating)
    if isinstance(rating, int):
        return str(int(rating))
    if isinstance(rating, float):
        if rating.is_integer():
            return str(int(rating))
        return str(float(rating))
    if isinstance(rating, Decimal):
        if rating == rating.to_integral_value():
            return str(int(rating))
        return _decimal_label(rating)
    if isinstance(rating, numbers.Integral):
        return str(int(rating))
    if isinstance(rating, numbers.Real):
        # int() of an integral real is exact at any magnitude,
        # and the equality test is carried out in the value's
        # own type, so no float conversion is involved at all.
        as_int = int(rating)
        if rating == as_int:
            return str(as_int)
        return _real_value_label(rating)
    return str(rating)


def _validate_ratings(ratings: Sequence, name: str) -> List[str]:
    """Coerce a rating sequence to a list of string labels."""
    if isinstance(ratings, (str, bytes, bytearray, memoryview, dict)):
        raise ValueError(
            f"`{name}` must be a sequence of labels, not a single "
            "string or dictionary. Pass one label per rated item."
        )
    if isinstance(ratings, (set, frozenset)):
        raise ValueError(
            f"`{name}` must be an ordered sequence of labels, not "
            "an unordered set: the ratings are paired by position, "
            "so their order has to be defined."
        )
    try:
        items = list(ratings)
    except TypeError as exc:
        raise ValueError(
            f"`{name}` must be a sequence of labels. Pass one "
            "label per rated item."
        ) from exc
    labels: List[str] = []
    for rating in items:
        if rating is None:
            raise ValueError(
                f"`{name}` contains a missing (None) rating. Every "
                "item must have a label from both raters."
            )
        if isinstance(rating, _COMPOSITE_TYPES):
            raise ValueError(
                f"`{name}` contains a nested "
                f"{type(rating).__name__} rating. Every rating must "
                "be a single label (a string, number, or boolean)."
            )
        if _is_nonfinite_number(rating):
            raise ValueError(
                f"`{name}` contains a non-finite (NaN or infinite) "
                "rating. Every item must have a finite label from "
                "both raters."
            )
        try:
            hash(rating)
        except Exception as exc:
            raise ValueError(
                f"`{name}` contains an unhashable "
                f"{type(rating).__name__} rating. Every rating must "
                "be a single label (a string, number, or boolean)."
            ) from exc
        if _is_missing_rating(rating):
            raise ValueError(
                f"`{name}` contains a missing rating (a value that "
                "is not equal to itself, such as NaT or a pandas "
                "missing value). Every item must have a label from "
                "both raters."
            )
        try:
            labels.append(_canonical_label(rating))
        except Exception as exc:
            raise ValueError(
                f"`{name}` contains a rating of type "
                f"{type(rating).__name__} that cannot be converted "
                "to a label."
            ) from exc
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
        and agreement expected by chance, and agreement
        for each label.

    Cohen's kappa is ``(observed - expected) / (1 - expected)``. When
    both raters use a single label throughout, expected agreement is
    1 and kappa is undefined; by convention this returns a kappa of
    1.0 when the raters agree on every item.

    Ratings are scored under string labels. Numeric ratings are
    labelled by value, so 1 and 1.0 are the same verdict; every
    other rating keeps its str() spelling. A rating that is
    missing (None, or a value that is not equal to itself, such
    as NaT), not finite (NaN or infinite), nested, or
    unhashable, is rejected with a ValueError: a broken verdict is surfaced
    to the caller, never silently scored as a category.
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
    # Count each list once: scanning both lists for every label
    # is O(n x k), quadratic when the labels are mostly distinct.
    first_counts = Counter(first)
    second_counts = Counter(second)
    agreed_counts = Counter(a for a, b in zip(first, second) if a == b)
    agreements = sum(agreed_counts.values())
    observed = agreements / num_items
    expected = sum(
        (first_counts[label] / num_items) * (second_counts[label] / num_items)
        for label in labels
    )
    if math.isclose(expected, 1.0, abs_tol=1e-9):
        kappa = 1.0 if observed == 1.0 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    per_class: Dict[str, PerClassAgreement] = {}
    for label in labels:
        first_count = first_counts[label]
        second_count = second_counts[label]
        agreed_count = agreed_counts[label]
        # Items at least one rater gave this label: both counts
        # minus the items both raters gave it.
        union_count = first_count + second_count - agreed_count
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
    """Parse a list of verdicts encoded as JSON from a test case."""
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

    Compares two sets of categorical verdicts over the same items,
    for example, an LLM judge's verdicts against human (gold)
    verdicts, or two LLM judges against each other, and scores their
    agreement with Cohen's kappa:

    - ``actual_output``: the first rater's verdicts, as a
      list encoded as JSON, e.g. ``'["pass", "fail", "pass"]'``.
    - ``expected_output``: the second rater's verdicts over the same
      items, in the same order, in the same format.

    The score is Cohen's kappa: 1.0 is perfect agreement, 0.0 is the
    agreement expected by chance given each rater's label
    frequencies, and negative values mean the raters agree less than
    chance. Unlike raw agreement rate, kappa stays meaningful when
    one label dominates (a judge that always says "pass" can have a
    high agreement rate but a kappa near 0). The full result,
    with observed agreement, expected agreement, and agreement
    for each label, is available on ``metric.result`` after
    measuring.

    No LLM is involved and repeated runs give the same result,
    so the metric can gate judge validation in CI at no cost.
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
        # The async entry point reuses the sync one, since this
        # metric has no async work of its own.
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
