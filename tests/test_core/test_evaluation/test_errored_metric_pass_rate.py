import math

from deepeval.evaluate.console_report import EvaluationConsoleReport
from deepeval.evaluate.types import TestResult as EvalTestResult
from deepeval.evaluate.utils import aggregate_metric_pass_rates
from deepeval.test_run.api import MetricData


def _metric(success, score, error=None) -> MetricData:
    return MetricData(
        name="Answer Relevancy",
        score=score,
        threshold=0.5,
        success=success,
        error=error,
    )


def _errored() -> MetricData:
    # What create_metric_data builds for a metric kept by ignore_errors:
    # no score, success forced to False, and the error message.
    return _metric(success=False, score=None, error="judge call failed")


def _result(name, metric_data) -> EvalTestResult:
    return EvalTestResult(
        name=name,
        success=bool(metric_data.success),
        input="test input",
        actual_output="test output",
        conversational=False,
        metrics_data=[metric_data],
        turns=None,
    )


def _results():
    return [
        _result("pass", _metric(success=True, score=1.0)),
        _result("fail", _metric(success=False, score=0.0)),
        _result("errored-1", _errored()),
        _result("errored-2", _errored()),
    ]


def test_errored_metrics_are_left_out_of_the_console_pass_rate():
    report = EvaluationConsoleReport(_results())
    table = (
        report._build_display_elements(truncate=False)
        .renderables[-1]
        .renderable
    )

    assert list(table.columns[0].cells)[0] == "Answer Relevancy"
    assert list(table.columns[1].cells)[0] == "0.50"
    assert (
        list(table.columns[2].cells)[0]
        == "50.00% | passed=1 | failed=1 | errored=2"
    )
    assert list(table.columns[3].cells)[0] == "4"


def test_errored_metrics_are_left_out_of_the_markdown_pass_rate(tmp_path):
    EvaluationConsoleReport(_results()).export_to_markdown(
        output_dir=str(tmp_path), evaluation_name="errored"
    )
    md = next(tmp_path.glob("errored_*.md")).read_text()

    assert "50.00% | passed=1 | failed=1 | errored=2" in md


def test_aggregate_metric_pass_rates_leaves_errored_metrics_out(capsys):
    rates = aggregate_metric_pass_rates(_results())

    assert rates == {"Answer Relevancy": 0.5}
    assert "(2 errored, not counted)" in capsys.readouterr().out


def test_aggregate_metric_pass_rates_all_errored_is_nan(capsys):
    rates = aggregate_metric_pass_rates(
        [_result("errored-1", _errored()), _result("errored-2", _errored())]
    )

    assert math.isnan(rates["Answer Relevancy"])
    assert "Answer Relevancy: N/A pass rate (2 errored, not counted)" in (
        capsys.readouterr().out
    )


def test_no_errors_keeps_the_pass_rate_format():
    results = _results()[:2]
    report = EvaluationConsoleReport(results)
    table = (
        report._build_display_elements(truncate=False)
        .renderables[-1]
        .renderable
    )

    assert list(table.columns[2].cells)[0] == "50.00% | passed=1 | failed=1"
    assert aggregate_metric_pass_rates(results) == {"Answer Relevancy": 0.5}
