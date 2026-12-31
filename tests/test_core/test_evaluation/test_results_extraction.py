import pytest

from deepeval.evaluate.utils import extract_span_test_results
from deepeval.tracing.api import (
    BaseApiSpan,
    MetricData,
    SpanApiType,
    TraceSpanApiStatus,
)


def _api_span(status, metrics_data):
    return BaseApiSpan(
        uuid="span-1",
        name="answer",
        status=status,
        type=SpanApiType.BASE,
        startTime="2026-01-01T00:00:00",
        endTime="2026-01-01T00:00:01",
        input="Capital of France?",
        output="Paris",
        metricsData=metrics_data,
    )


def test_extract_span_result_success_with_enum_status():
    span_enum = _api_span(
        TraceSpanApiStatus.SUCCESS, [MetricData(name="m", success=True)]
    )

    res = extract_span_test_results(span_enum)[0]
    assert res.success is True


@pytest.mark.parametrize(
    "status, metric_successes, expected",
    [
        (TraceSpanApiStatus.SUCCESS, [True, False], False),
        (TraceSpanApiStatus.SUCCESS, [None], None),
        (TraceSpanApiStatus.ERRORED, [True], False),
    ],
)
def test_extract_span_result_success_from_api_span(
    status, metric_successes, expected
):
    span = _api_span(
        status,
        [
            MetricData(name=f"m{i}", success=success)
            for i, success in enumerate(metric_successes)
        ],
    )

    res = extract_span_test_results(span)[0]
    assert res.success is expected


def test_extract_span_result_ignores_flaky_metric_verdicts():
    span = _api_span(
        TraceSpanApiStatus.SUCCESS,
        [
            MetricData(name="flaky", success=False, flaky=True),
            MetricData(name="steady", success=True),
        ],
    )

    res = extract_span_test_results(span)[0]
    assert res.success is True
