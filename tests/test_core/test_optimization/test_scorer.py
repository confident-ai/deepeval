from types import SimpleNamespace

import pytest

from deepeval.optimizer.scorer import Scorer
from deepeval.optimizer.scorer import scorer as scorer_module


class _ScoredMetric:
    """Metric stub with a fixed score per instance.

    Two instances of this same class must count as two separate metrics.
    """

    def __init__(self, score: float = 0.0):
        self.score = score

    def measure(self, test_case, *_args, **_kwargs):
        return self.score

    async def a_measure(self, test_case, *_args, **_kwargs):
        return self.score


def _build_scorer(monkeypatch, metrics):
    # Bypass __init__: it initializes an optimizer model we don't need here.
    scorer = Scorer.__new__(Scorer)
    scorer.metrics = metrics
    scorer.generate = lambda *_args, **_kwargs: "actual"

    async def a_generate(*_args, **_kwargs):
        return "actual"

    scorer.a_generate = a_generate
    scorer._golden_to_test_case = lambda *_args, **_kwargs: None

    monkeypatch.setattr(
        scorer_module,
        "_measure_no_indicator",
        lambda metric, _test_case: metric.measure(None),
    )

    async def a_measure_no_indicator(metric, _test_case):
        return await metric.a_measure(None)

    monkeypatch.setattr(
        scorer_module, "_a_measure_no_indicator", a_measure_no_indicator
    )
    return scorer


def test_score_one_averages_every_metric_instance(monkeypatch):
    scorer = _build_scorer(
        monkeypatch, [_ScoredMetric(1.0), _ScoredMetric(0.0)]
    )

    assert scorer._score_one(
        SimpleNamespace(prompts={}), None
    ) == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_a_score_one_averages_every_metric_instance(monkeypatch):
    scorer = _build_scorer(
        monkeypatch, [_ScoredMetric(1.0), _ScoredMetric(0.0)]
    )

    assert await scorer._a_score_one(
        SimpleNamespace(prompts={}), None
    ) == pytest.approx(0.5)
