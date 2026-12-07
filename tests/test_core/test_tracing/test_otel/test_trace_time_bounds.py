import pytest

from deepeval.tracing.otel.utils import set_trace_time
from deepeval.tracing.types import BaseSpan, Trace, TraceSpanStatus


@pytest.mark.parametrize(
    "intervals, expected",
    [
        ([(10, 12), (13, 14)], (10, 14)),
        ([(11, 15), (10, 12)], (10, 15)),
        ([(10, 10)], (10, 10)),
        ([(10, 12)], (10, 12)),
        ([(9, None), (10, 12)], (10, 12)),
    ],
)
def test_trace_interval_contains_all_completed_root_spans(intervals, expected):
    trace = Trace(
        uuid="trace",
        status=TraceSpanStatus.SUCCESS,
        start_time=99,
        root_spans=[
            BaseSpan(
                uuid=str(index),
                trace_uuid="trace",
                status=TraceSpanStatus.SUCCESS,
                start_time=start,
                end_time=end,
            )
            for index, (start, end) in enumerate(intervals)
        ],
    )

    set_trace_time(trace)

    assert (trace.start_time, trace.end_time) == expected


@pytest.mark.parametrize("intervals", [[], [(10, None)]])
def test_no_completed_roots_preserves_existing_trace_interval(intervals):
    trace = Trace(
        uuid="trace",
        status=TraceSpanStatus.IN_PROGRESS,
        start_time=7,
        end_time=8,
        root_spans=[
            BaseSpan(
                uuid=str(index),
                trace_uuid="trace",
                status=TraceSpanStatus.IN_PROGRESS,
                start_time=start,
                end_time=end,
            )
            for index, (start, end) in enumerate(intervals)
        ],
    )

    set_trace_time(trace)

    assert (trace.start_time, trace.end_time) == (7, 8)
