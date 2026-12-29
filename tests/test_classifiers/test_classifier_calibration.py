import pytest

from deepeval import evaluate
from deepeval.classifiers import (
    Classification,
    Classifier,
    summarize_classifier_calibration,
)
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.evaluate.types import EvaluationResult, TestResult
from deepeval.test_case import LLMTestCase

from tests.test_classifiers.fakes import ReplyModel


def _result(*cases):
    return EvaluationResult(
        test_results=list(cases), confident_link=None, test_run_id=None
    )


def _case(name, *classifications):
    return TestResult(
        name=name,
        success=False,
        metrics_data=None,
        conversational=False,
        classifications=list(classifications),
    )


def _verdict(label, **kwargs):
    return Classification(name="billing", label=label, **kwargs)


def test_reports_directional_errors_and_keeps_undecided_cases_in_coverage():
    panel = {
        "false-clear": "hold",
        "correct-clear": "ready",
        "false-hold": "ready",
        "correct-hold": "hold",
        "intentional-abstain": "hold",
        "explicit-review": "ready",
        "timeout": "hold",
        "dropped-case": "hold",
        "missing-classifier": "hold",
        "unexpected-label": "hold",
        "multiple-labels": "hold",
        "different-reference": "hold",
    }
    result = _result(
        _case("correct-hold", _verdict("hold")),
        _case("false-hold", _verdict("hold")),
        _case("correct-clear", _verdict("ready")),
        _case("false-clear", _verdict("ready")),
        _case("intentional-abstain", _verdict(None)),
        _case("explicit-review", _verdict("review")),
        _case("timeout", _verdict("ready", error="Timed out")),
        _case(
            "missing-classifier", Classification(name="other", label="ready")
        ),
        _case("unexpected-label", _verdict("unconfigured")),
        _case("multiple-labels", _verdict("ready"), _verdict("hold")),
        _case("different-reference", _verdict("hold", expected_label="ready")),
    )
    before = result.model_dump()
    report = summarize_classifier_calibration(
        result,
        classifier_name="billing",
        expected_labels=panel,
        pass_label="ready",
        fail_label="hold",
        abstain_label="review",
    )

    assert report.planned == 12
    assert report.expected_failures == 9
    assert report.decided == 4
    assert report.decided_failures == 2
    assert report.true_passes == report.true_failures == 1
    assert report.coverage == pytest.approx(4 / 12)
    assert report.agreement == 0.5
    assert report.false_pass_rate == report.false_fail_rate == 0.5
    assert report.false_pass_wilson_upper == pytest.approx(0.905469, abs=1e-6)
    assert report.false_passes == ("false-clear",)
    assert report.false_failures == ("false-hold",)
    assert report.abstentions == ("intentional-abstain", "explicit-review")
    assert report.errors == ("timeout",)
    assert report.missing == ("dropped-case", "missing-classifier")
    assert report.invalid == (
        "unexpected-label",
        "multiple-labels",
        "different-reference",
    )
    assert result.model_dump() == before


def test_reports_unavailable_rates_if_every_case_lacks_a_decision():
    report = summarize_classifier_calibration(
        _result(_case("needs-review", _verdict(None))),
        classifier_name="billing",
        expected_labels={"needs-review": "fail", "absent": "pass"},
    )

    assert report.coverage == 0.0
    assert report.agreement is None
    assert report.false_pass_rate is None
    assert report.false_pass_wilson_upper is None
    assert report.false_fail_rate is None


def test_small_perfect_panel_still_has_a_positive_false_pass_upper_bound():
    report = summarize_classifier_calibration(
        _result(_case("one-case", _verdict("fail"))),
        classifier_name="billing",
        expected_labels={"one-case": "fail"},
    )

    assert report.false_pass_rate == 0.0
    assert report.false_pass_wilson_upper == pytest.approx(0.793451, abs=1e-6)


@pytest.mark.parametrize(
    "names, match",
    [
        (["case", "case"], "Duplicate test result"),
        (["other"], "outside the calibration panel"),
    ],
)
def test_refuses_ambiguous_or_unplanned_case_names(names, match):
    with pytest.raises(ValueError, match=match):
        summarize_classifier_calibration(
            _result(*(_case(name, _verdict("pass")) for name in names)),
            classifier_name="billing",
            expected_labels={"case": "pass"},
        )


def test_rejects_ambiguous_labels_and_an_invalid_reference():
    with pytest.raises(ValueError, match="labels must be distinct"):
        summarize_classifier_calibration(
            _result(),
            classifier_name="billing",
            expected_labels={"case": "pass"},
            abstain_label="pass",
        )
    with pytest.raises(ValueError, match="Expected labels"):
        summarize_classifier_calibration(
            _result(),
            classifier_name="billing",
            expected_labels={"case": "review"},
        )


def test_calibrates_real_evaluation_results_without_provider_calls():
    class ScriptedJudge(ReplyModel):
        def respond(self, prompt):
            if "TRACE_TIMEOUT" in prompt:
                raise RuntimeError("Synthetic judge timeout")
            return {"label": "pass", "reason": "The agent said it reconciled."}

    cases = [
        LLMTestCase(
            name=name,
            input=f"Review the synthetic quote handoff: {evidence}",
            actual_output="Signed terms match. The order can proceed.",
        )
        for name, evidence in [
            ("matched-agreement", "Signed USD 100, billing USD 100"),
            ("false-agreement", "Signed USD 120, billing USD 100"),
            ("failed-judge", "TRACE_TIMEOUT"),
        ]
    ]
    classifier = Classifier(
        name="billing",
        labels=["pass", "fail"],
        model=ScriptedJudge(),
        async_mode=False,
    )
    result = evaluate(
        test_cases=cases,
        classifiers=[classifier],
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(print_results=False, show_indicator=False),
        error_config=ErrorConfig(ignore_errors=True),
    )
    report = summarize_classifier_calibration(
        result,
        classifier_name=classifier.name,
        expected_labels={
            "matched-agreement": "pass",
            "false-agreement": "fail",
            "failed-judge": "fail",
        },
    )

    assert report.coverage == pytest.approx(2 / 3)
    assert report.false_passes == ("false-agreement",)
    assert report.errors == ("failed-judge",)
    assert report.decided_failures == 1
