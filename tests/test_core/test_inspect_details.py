import pytest

from deepeval.inspect.types import MetricData


@pytest.mark.parametrize(
    "threshold, expected", [(None, "0.75"), (0.0, "0.75 / 0.00")]
)
def test_metric_block_renders_optional_threshold(threshold, expected):
    pytest.importorskip("textual")
    from deepeval.inspect.widgets.details import _metric_block

    metric = MetricData(name="Answer", score=0.75, threshold=threshold)
    headline = _metric_block(metric)[0].renderable

    assert headline.plain.endswith(expected)
