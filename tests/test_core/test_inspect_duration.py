import pytest

from deepeval.inspect.types import BaseSpan, duration_ms


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ("2026-01-01T00:00:00", "2026-01-01T00:00:01Z", None),
        ("2026-01-01T00:00:00+01:00", "2026-01-01T00:00:01", None),
        ("2026-01-01T00:00:00", "2026-01-01T00:00:01", 1000),
        ("2026-01-01T01:00:00+01:00", "2026-01-01T00:00:01Z", 1000),
    ],
)
def test_span_duration_with_optional_offsets(start, end, expected):
    span = BaseSpan(
        uuid="example",
        type="base",
        status="SUCCESS",
        startTime=start,
        endTime=end,
    )

    assert duration_ms(span) == expected
