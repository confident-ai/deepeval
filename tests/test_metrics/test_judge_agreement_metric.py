"""Tests for JudgeAgreementMetric and compute_judge_agreement.

These tests run without any API key: the metric is deterministic.
The worked example below was computed by hand:

    first:  pass pass fail pass fail fail pass fail pass fail
    second: pass fail fail pass fail pass pass fail fail fail

Agreements: 7 of 10, so observed agreement is 0.7.
Label frequencies: first rates 5 pass / 5 fail, second rates
4 pass / 6 fail, so agreement expected by chance is
(5/10)(4/10) + (5/10)(6/10) = 0.5, and Cohen's kappa is
(0.7 - 0.5) / (1 - 0.5) = 0.4.
Agreement for each label: 'pass' was used by at least one rater on 6
items and agreed on 3 (0.5); 'fail' on 7 items, agreed on 4 (4/7).
"""

import json
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from deepeval.metrics.community import JudgeAgreementMetric
from deepeval.metrics.community.judge_agreement.judge_agreement import (
    cohens_kappa,
    compute_judge_agreement,
)
from deepeval.test_case import LLMTestCase

WORKED_FIRST = [
    "pass",
    "pass",
    "fail",
    "pass",
    "fail",
    "fail",
    "pass",
    "fail",
    "pass",
    "fail",
]
WORKED_SECOND = [
    "pass",
    "fail",
    "fail",
    "pass",
    "fail",
    "pass",
    "pass",
    "fail",
    "fail",
    "fail",
]


def make_test_case(first, second):
    return LLMTestCase(
        input="Validate the judge against human verdicts.",
        actual_output=json.dumps(first),
        expected_output=json.dumps(second),
    )


def test_worked_example_exact_values():
    result = compute_judge_agreement(WORKED_FIRST, WORKED_SECOND)

    assert result.num_items == 10
    assert result.labels == ["fail", "pass"]
    assert result.observed_agreement == pytest.approx(0.7)
    assert result.expected_agreement == pytest.approx(0.5)
    assert result.kappa == pytest.approx(0.4)

    pass_stats = result.per_class_agreement["pass"]
    assert pass_stats.first_count == 5
    assert pass_stats.second_count == 4
    assert pass_stats.agreed_count == 3
    assert pass_stats.agreement == pytest.approx(0.5)

    fail_stats = result.per_class_agreement["fail"]
    assert fail_stats.first_count == 5
    assert fail_stats.second_count == 6
    assert fail_stats.agreed_count == 4
    assert fail_stats.agreement == pytest.approx(4 / 7)


def test_perfect_agreement():
    ratings = ["yes", "no", "yes", "yes", "no"]
    result = compute_judge_agreement(ratings, ratings)

    assert result.observed_agreement == 1.0
    assert result.kappa == 1.0


def test_chance_agreement():
    # Observed agreement (0.5) equals agreement expected by chance
    # (0.5), so kappa is 0 even though the raters agree half the
    # time.
    first = ["pass", "pass", "fail", "fail"]
    second = ["pass", "fail", "pass", "fail"]
    result = compute_judge_agreement(first, second)

    assert result.observed_agreement == pytest.approx(0.5)
    assert result.expected_agreement == pytest.approx(0.5)
    assert result.kappa == pytest.approx(0.0)


def test_systematic_disagreement():
    first = ["pass", "pass", "fail", "fail"]
    second = ["fail", "fail", "pass", "pass"]
    result = compute_judge_agreement(first, second)

    assert result.observed_agreement == 0.0
    assert result.kappa == pytest.approx(-1.0)


def test_multi_class_labels():
    first = ["a", "b", "c", "a"]
    second = ["a", "b", "c", "b"]
    result = compute_judge_agreement(first, second)

    assert result.labels == ["a", "b", "c"]
    assert result.observed_agreement == pytest.approx(0.75)
    assert result.expected_agreement == pytest.approx(0.3125)
    assert result.kappa == pytest.approx(7 / 11)


def test_single_class_edge_case():
    # Both raters use one label throughout: expected agreement is
    # 1, kappa is undefined, and the documented convention returns
    # 1.0 because the raters agree on every item.
    result = compute_judge_agreement(
        ["pass", "pass", "pass"], ["pass", "pass", "pass"]
    )

    assert result.observed_agreement == 1.0
    assert result.expected_agreement == 1.0
    assert result.kappa == 1.0


def test_opposing_single_labels():
    # Each rater uses a single label, but never the same one:
    # observed agreement and agreement expected by chance are
    # both 0.
    result = compute_judge_agreement(["pass", "pass"], ["fail", "fail"])

    assert result.observed_agreement == 0.0
    assert result.expected_agreement == 0.0
    assert result.kappa == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        compute_judge_agreement(["pass"], ["pass", "fail"])


def test_empty_inputs_raise():
    with pytest.raises(ValueError, match="At least one rated item"):
        compute_judge_agreement([], [])


def test_missing_rating_raises():
    with pytest.raises(ValueError, match="missing"):
        compute_judge_agreement(["pass", None], ["pass", "fail"])


def test_bare_string_ratings_raise():
    with pytest.raises(ValueError, match="not a single string"):
        compute_judge_agreement("pass", ["pass"])


def test_dict_ratings_raise():
    with pytest.raises(ValueError, match="dictionary"):
        compute_judge_agreement({"pass": 1}, ["pass"])


def test_nested_dict_rating_raises():
    with pytest.raises(ValueError, match="nested"):
        compute_judge_agreement([{"verdict": "pass"}], [{"verdict": "pass"}])


def test_nested_list_rating_raises():
    with pytest.raises(ValueError, match="nested"):
        compute_judge_agreement([["pass"]], [["pass"]])


def test_cohens_kappa_helper():
    assert cohens_kappa(WORKED_FIRST, WORKED_SECOND) == pytest.approx(0.4)


def test_metric_scores_worked_example():
    metric = JudgeAgreementMetric(threshold=0.6)
    score = metric.measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert score == pytest.approx(0.4)
    assert metric.score == pytest.approx(0.4)
    assert metric.is_successful() is False
    assert metric.result is not None
    assert metric.result.kappa == pytest.approx(0.4)
    assert metric.reason is not None
    assert "0.400" in metric.reason
    assert "10 items" in metric.reason


def test_metric_passes_at_lower_threshold():
    metric = JudgeAgreementMetric(threshold=0.3)
    metric.measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert metric.is_successful() is True


def test_metric_perfect_agreement_passes_default_threshold():
    ratings = ["yes", "no", "yes", "no"]
    metric = JudgeAgreementMetric()
    score = metric.measure(make_test_case(ratings, ratings))

    assert score == 1.0
    assert metric.is_successful() is True


def test_metric_strict_mode_passes_on_perfect_agreement():
    ratings = ["pass", "fail", "pass"]
    metric = JudgeAgreementMetric(strict_mode=True)
    score = metric.measure(make_test_case(ratings, ratings))

    assert score == 1.0
    assert metric.is_successful() is True


def test_metric_strict_mode_zeroes_score_below_perfect():
    metric = JudgeAgreementMetric(strict_mode=True)
    score = metric.measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert metric.threshold == 1.0
    assert score == 0
    assert metric.is_successful() is False


async def test_metric_a_measure_matches_measure():
    metric = JudgeAgreementMetric(threshold=0.6)
    score = await metric.a_measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert score == pytest.approx(0.4)
    assert metric.result is not None
    assert metric.result.kappa == pytest.approx(0.4)


def test_metric_threshold_none_is_score_only():
    metric = JudgeAgreementMetric(threshold=None)
    score = metric.measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert score == pytest.approx(0.4)
    assert metric.is_successful() is None


def test_metric_accepts_numeric_json_verdicts():
    # JSON verdicts that are not strings are coerced to string
    # labels:
    # [1, 0, 1] vs [1, 0, 0] gives kappa 0.4.
    metric = JudgeAgreementMetric()
    test_case = LLMTestCase(
        input="Validate the judge.",
        actual_output="[1, 0, 1]",
        expected_output="[1, 0, 0]",
    )
    score = metric.measure(test_case)

    assert score == pytest.approx(0.4)
    assert metric.result is not None
    assert metric.result.labels == ["0", "1"]


def test_metric_accepts_boolean_json_verdicts():
    # Boolean JSON verdicts are coerced to string labels:
    # [true, false, true] vs [true, false, false] gives kappa 0.4.
    metric = JudgeAgreementMetric()
    test_case = LLMTestCase(
        input="Validate the judge.",
        actual_output="[true, false, true]",
        expected_output="[true, false, false]",
    )
    score = metric.measure(test_case)

    assert score == pytest.approx(0.4)
    assert metric.result is not None
    assert metric.result.labels == ["False", "True"]


def test_metric_include_reason_false():
    metric = JudgeAgreementMetric(include_reason=False)
    metric.measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert metric.reason is None


def test_metric_verbose_mode_populates_logs():
    metric = JudgeAgreementMetric(verbose_mode=True)
    metric.measure(make_test_case(WORKED_FIRST, WORKED_SECOND))

    assert metric.verbose_logs
    assert "Cohen's kappa" in metric.verbose_logs


def test_metric_rejects_non_json_output():
    metric = JudgeAgreementMetric()
    test_case = LLMTestCase(
        input="Validate the judge.",
        actual_output="pass, fail, pass",
        expected_output='["pass", "fail", "pass"]',
    )

    with pytest.raises(ValueError, match="JSON-encoded list"):
        metric.measure(test_case)


def test_metric_rejects_nested_json_verdicts():
    metric = JudgeAgreementMetric()
    test_case = LLMTestCase(
        input="Validate the judge.",
        actual_output='[{"verdict": "pass"}]',
        expected_output='[{"verdict": "pass"}]',
    )

    with pytest.raises(ValueError, match="nested"):
        metric.measure(test_case)


def test_metric_rejects_mismatched_verdict_lists():
    metric = JudgeAgreementMetric()
    test_case = make_test_case(["pass"], ["pass", "fail"])

    with pytest.raises(ValueError, match="same length"):
        metric.measure(test_case)


def test_nonfinite_json_verdicts_raise():
    # Python's json encoder emits the bare tokens NaN, Infinity,
    # and -Infinity for floats that are not finite, and
    # json.loads hands them back as floats. They used to be scored as the labels
    # 'nan', 'inf', and '-inf' instead of rejected.
    for raw in (
        '[NaN, "pass"]',
        '[Infinity, "pass"]',
        '[-Infinity, "pass"]',
    ):
        metric = JudgeAgreementMetric()
        test_case = LLMTestCase(
            input="Validate the judge.",
            actual_output=raw,
            expected_output='["pass", "pass"]',
        )

        with pytest.raises(ValueError, match="non-finite"):
            metric.measure(test_case)


def test_nonfinite_direct_ratings_raise():
    # The same rejection of values that are not finite applies
    # to every numeric type a caller can hand to the helper
    # directly, not only float.
    for bad in (
        float("nan"),
        float("inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        complex(float("nan"), 0.0),
    ):
        with pytest.raises(ValueError, match="non-finite"):
            compute_judge_agreement([bad, "pass"], ["pass", "pass"])


def test_numeric_spellings_score_by_value():
    # 1.0 and 1 are the same verdict; spelling them differently
    # used to split them into distinct labels and score kappa 0
    # where the value pairing gives 0.4.
    result = compute_judge_agreement([1.0, 2.0, 1.0], [1, 2, 2])

    assert result.labels == ["1", "2"]
    assert result.kappa == pytest.approx(0.4)


def test_numeric_json_spellings_score_by_value():
    metric = JudgeAgreementMetric()
    test_case = LLMTestCase(
        input="Validate the judge.",
        actual_output="[1.0, 2.0, 1.0]",
        expected_output="[1, 2, 2]",
    )

    assert metric.measure(test_case) == pytest.approx(0.4)
    assert metric.result is not None
    assert metric.result.labels == ["1", "2"]


def test_negative_zero_scores_as_zero():
    result = compute_judge_agreement([-0.0, 1.0], [0, 1])

    assert result.labels == ["0", "1"]
    assert result.kappa == 1.0


def test_decimal_verdicts_score_by_value():
    result = compute_judge_agreement(
        [Decimal("1.0"), Decimal("2.0"), Decimal("1.0")], [1, 2, 2]
    )

    assert result.labels == ["1", "2"]
    assert result.kappa == pytest.approx(0.4)

    result = compute_judge_agreement(
        [Decimal("1.5"), Decimal("2.5")],
        [Decimal("1.5"), Decimal("2.5")],
    )

    assert result.labels == ["1.5", "2.5"]
    assert result.kappa == 1.0


def test_fraction_verdicts_score_by_value():
    # A fraction and a float with the same value are one label:
    # Fraction(1, 2) used to be labelled "1/2" while 0.5 was
    # labelled "0.5", so two equal ratings scored as a
    # disagreement and kappa came out 0 where it should be 0.4.
    result = compute_judge_agreement(
        [Fraction(1, 2), Fraction(3, 2), Fraction(1, 2)],
        [0.5, 1.5, 1.5],
    )

    assert result.labels == ["0.5", "1.5"]
    assert result.kappa == pytest.approx(0.4)

    # A fraction with a finite decimal expansion shares its
    # label with the matching Decimal spelling of the value.
    result = compute_judge_agreement(
        [Fraction(1, 10), Fraction(1, 5)],
        [Decimal("0.1"), Decimal("0.2")],
    )

    assert result.labels == ["0.1", "0.2"]
    assert result.kappa == 1.0


def test_unordered_ratings_raise():
    # A set has no defined order, and the ratings are paired by
    # position; a set used to be paired in hash order, so the
    # same inputs could score differently between runs.
    with pytest.raises(ValueError, match="unordered"):
        compute_judge_agreement({"pass", "fail"}, {"pass", "fail"})


def test_binary_buffer_ratings_raise():
    # A bytearray iterates as its byte values, not as labels; it
    # is a single binary value, like the bytes form already
    # rejected.
    with pytest.raises(ValueError, match="not a single string"):
        compute_judge_agreement(bytearray(b"ab"), ["97", "98"])


def test_composite_ratings_raise():
    # Composite values are not single labels; a tuple or a bytes
    # value used to be stringified into a label instead of
    # rejected like a nested list or dict.
    with pytest.raises(ValueError, match="nested"):
        compute_judge_agreement([("pass", "fail")], [("pass", "fail")])
    with pytest.raises(ValueError, match="nested"):
        compute_judge_agreement([b"pass"], ["pass"])


def test_non_sequence_ratings_raise():
    with pytest.raises(ValueError, match="must be a sequence of labels"):
        compute_judge_agreement(None, ["pass"])


def test_missing_sentinel_ratings_raise():
    # The pandas missing sentinels are not equal to themselves
    # (pd.NA has no equality truth value at all); they used to be
    # scored as the labels '<NA>' and 'NaT'.
    pd = pytest.importorskip("pandas")

    with pytest.raises(ValueError, match="missing"):
        compute_judge_agreement([pd.NA, "pass"], ["pass", "pass"])
    with pytest.raises(ValueError, match="missing"):
        compute_judge_agreement([pd.NaT, "pass"], ["pass", "pass"])


def test_numpy_numeric_ratings():
    np = pytest.importorskip("numpy")

    with pytest.raises(ValueError, match="non-finite"):
        compute_judge_agreement([np.float32("nan"), "pass"], ["pass", "pass"])

    result = compute_judge_agreement(
        [np.float32(1.0), np.float32(2.0), np.float32(1.0)],
        [1, 2, 2],
    )

    assert result.labels == ["1", "2"]
    assert result.kappa == pytest.approx(0.4)


def test_decimal_labels_ignore_caller_precision():
    # Decimal.normalize() rounds to the caller's context
    # precision, so with precision 6 the distinct values
    # 0.1234561 and 0.1234562 used to collapse onto the one
    # label "0.123456" and score kappa 1.0.
    with localcontext() as ctx:
        ctx.prec = 6
        result = compute_judge_agreement(
            [Decimal("0.1234561")], [Decimal("0.1234562")]
        )

    assert result.labels == ["0.1234561", "0.1234562"]
    assert result.kappa == pytest.approx(0.0)


def test_many_distinct_labels_score_correctly():
    # Mostly-distinct labels used to make scoring quadratic:
    # both lists were rescanned for every label.
    n = 500
    first = [f"label-{i}" for i in range(n)]
    second = [f"label-{i}" for i in range(n)]
    result = compute_judge_agreement(first, second)

    assert result.num_items == n
    assert result.kappa == 1.0
    assert result.per_class_agreement["label-0"].agreed_count == 1
    assert result.per_class_agreement["label-0"].agreement == pytest.approx(1.0)

    rotated = first[1:] + first[:1]
    result = compute_judge_agreement(first, rotated)

    assert result.observed_agreement == pytest.approx(0.0)
    assert result.expected_agreement == pytest.approx(1 / n)
    assert result.kappa == pytest.approx(-1 / (n - 1))
    assert result.per_class_agreement["label-0"].agreed_count == 0
    assert result.per_class_agreement["label-0"].agreement == pytest.approx(0.0)
