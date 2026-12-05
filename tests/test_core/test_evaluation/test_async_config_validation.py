import asyncio

import pytest

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class ConcurrencyCount:
    def __index__(self):
        return 2


@pytest.mark.parametrize("count", [1.5, 2.0, float("nan"), float("inf")])
def test_concurrency_rejects_noninteger_counts(count):
    with pytest.raises(TypeError, match="max_concurrent.*integer"):
        AsyncConfig(max_concurrent=count)


@pytest.mark.parametrize("count", [None, "2", []])
def test_concurrency_reports_invalid_types(count):
    with pytest.raises(TypeError, match="max_concurrent.*integer"):
        AsyncConfig(max_concurrent=count)


@pytest.mark.parametrize("count", [0, -1, -20])
def test_concurrency_keeps_positive_bound_validation(count):
    with pytest.raises(ValueError, match="max_concurrent.*at least 1"):
        AsyncConfig(max_concurrent=count)


@pytest.mark.parametrize("count", [1, 2, 20, ConcurrencyCount()])
def test_integer_counts_keep_the_async_limit(count):
    config = AsyncConfig(max_concurrent=count)
    assert type(config.max_concurrent) is int

    async def run_workers():
        semaphore = asyncio.Semaphore(config.max_concurrent)
        active = 0
        peak = 0

        async def worker():
            nonlocal active, peak
            async with semaphore:
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0)
                active -= 1

        await asyncio.gather(*(worker() for _ in range(6)))
        return peak

    assert asyncio.run(run_workers()) == min(config.max_concurrent, 6)


class PeakMetric(BaseMetric):
    active = 0
    peak = 0

    def __init__(self):
        self.threshold = 0.5
        self.verbose_mode = False

    def measure(self, test_case):
        self.score = 1.0
        self.success = True
        return self.score

    async def a_measure(self, test_case, **kwargs):
        PeakMetric.active += 1
        PeakMetric.peak = max(PeakMetric.peak, PeakMetric.active)
        try:
            await asyncio.sleep(0)
            return self.measure(test_case)
        finally:
            PeakMetric.active -= 1

    def is_successful(self):
        return bool(self.success)


@pytest.mark.parametrize("count", [1, 2])
def test_public_evaluate_respects_integer_concurrency(count):
    PeakMetric.active = 0
    PeakMetric.peak = 0
    result = evaluate(
        test_cases=[
            LLMTestCase(input=str(i), actual_output="ok") for i in range(6)
        ],
        metrics=[PeakMetric()],
        async_config=AsyncConfig(max_concurrent=count),
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        display_config=DisplayConfig(
            show_indicator=False, print_results=False, inspect_after_run=False
        ),
    )
    assert len(result.test_results) == 6
    assert all(case.success for case in result.test_results)
    assert 1 <= PeakMetric.peak <= count
    assert PeakMetric.active == 0
