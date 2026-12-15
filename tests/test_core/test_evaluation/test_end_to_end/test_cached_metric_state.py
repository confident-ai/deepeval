from unittest.mock import Mock

import pytest

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run import global_test_run_manager
from deepeval.test_run.cache import global_test_run_cache_manager


class _CachedMetric(BaseMetric):
    def __init__(self, score):
        self.threshold = 0.5
        self._score = score

    @property
    def __name__(self):
        return "CachedMetric"

    def measure(self, test_case, **kwargs):
        self.score = self._score
        self.reason = "Measured locally"
        self.success = self.score >= self.threshold
        self.evaluation_cost = 0.25
        self.input_tokens = 8
        self.output_tokens = 4
        self.verbose_logs = "Local evaluation details"
        return self.score

    async def a_measure(self, test_case, **kwargs):
        return self.measure(test_case, **kwargs)

    def is_successful(self):
        return self.success


@pytest.fixture
def isolated_cache(monkeypatch):
    for name in (
        "cached_test_run",
        "temp_cached_test_run",
        "disable_write_cache",
    ):
        monkeypatch.setattr(global_test_run_cache_manager, name, None)
    global_test_run_manager.reset()
    yield
    global_test_run_manager.reset()


@pytest.mark.parametrize("score", [0.0, 1.0])
@pytest.mark.parametrize("reuse_metric", [False, True])
def test_sync_cache_restores_metric_state(isolated_cache, score, reuse_metric):
    case = LLMTestCase(input="ping", actual_output="pong")
    metric = _CachedMetric(score)
    config = dict(
        test_cases=[case],
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
    )
    evaluate(
        metrics=[metric],
        cache_config=CacheConfig(use_cache=False),
        **config,
    )

    if reuse_metric:
        metric.score = 1.0 - score
        metric.reason = "Stale reason"
        metric.success = not metric.success
        metric.evaluation_cost = 99
        metric.input_tokens = 99
        metric.output_tokens = 99
        metric.verbose_logs = "Stale logs"
    else:
        metric = _CachedMetric(score)
    metric.measure = Mock(side_effect=AssertionError("Cache was not used"))
    # Reload the serialized cache, rather than reusing its in-memory objects.
    global_test_run_cache_manager.cached_test_run = None
    global_test_run_cache_manager.temp_cached_test_run = None
    result = evaluate(
        metrics=[metric],
        cache_config=CacheConfig(use_cache=True),
        **config,
    )

    metric.measure.assert_not_called()
    data = result.test_results[0].metrics_data[0]
    assert data.score == score
    assert data.evaluation_cost == 0
    for field in (
        "score",
        "reason",
        "success",
        "evaluation_cost",
        "input_tokens",
        "output_tokens",
        "verbose_logs",
    ):
        assert getattr(metric, field) == getattr(data, field), field
