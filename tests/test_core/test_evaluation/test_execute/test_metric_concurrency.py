import asyncio

from deepeval import evaluate
from deepeval.evaluate import (
    AsyncConfig,
    CacheConfig,
    DisplayConfig,
    ErrorConfig,
)
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

_TRACKER = {"active": 0, "peak": 0}


class _SlowMetric(BaseMetric):
    threshold = 0.5

    def __init__(self, name):
        self.name = name
        self.skipped = False
        self.error = None
        self.success = None
        self.score = None
        self.reason = None

    @property
    def __name__(self):
        return self.name

    def measure(self, test_case, *_args, **_kwargs):
        raise NotImplementedError

    async def a_measure(self, test_case, *_args, **_kwargs):
        _TRACKER["active"] += 1
        _TRACKER["peak"] = max(_TRACKER["peak"], _TRACKER["active"])
        try:
            await asyncio.sleep(0.02)
        finally:
            _TRACKER["active"] -= 1
        self.score = 1.0
        self.success = True
        self.reason = "ok"
        return self.score


def test_max_concurrent_bounds_metric_evaluations():
    _TRACKER["active"] = 0
    _TRACKER["peak"] = 0
    test_cases = [
        LLMTestCase(input=f"question {i}", actual_output="answer")
        for i in range(2)
    ]
    metrics = [_SlowMetric(f"metric {i}") for i in range(3)]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(max_concurrent=2, throttle_value=0),
        display_config=DisplayConfig(
            show_indicator=False,
            print_results=False,
            inspect_after_run=False,
        ),
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        error_config=ErrorConfig(ignore_errors=False),
    )

    assert _TRACKER["peak"] == 2
    assert len(result.test_results) == 2
    for test_result in result.test_results:
        scores = [metric_data.score for metric_data in test_result.metrics_data]
        assert scores == [1.0, 1.0, 1.0]
