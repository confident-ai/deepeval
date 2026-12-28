import time
import asyncio
import pytest

from deepeval.evaluate import execute as execute_module
from deepeval.metrics import ExactMatchMetric
from deepeval.metrics.base_metric import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.evaluate.configs import (
    ErrorConfig,
    DisplayConfig,
    CacheConfig,
    AsyncConfig,
)
from tests.test_core.stubs import _SleepyMetric, _PerAttemptTimeoutMetric


class _GatedMetric(BaseMetric):
    threshold = 0.5

    def __init__(self, started, release, stopped):
        self.started = started
        self.release = release
        self.stopped = stopped

    async def a_measure(self, test_case, *args, **kwargs):
        if test_case.input == "fails":
            await self.started.wait()
            raise RuntimeError("judge failed")
        if test_case.input == "in flight":
            self.started.set()
            try:
                await self.release.wait()
            finally:
                await asyncio.sleep(0)
                self.stopped.set()
        self.score = 1.0
        self.success = True
        return self.score


@pytest.mark.asyncio
@pytest.mark.parametrize("show_indicator", [False, True])
async def test_failed_case_drains_in_flight_cases(show_indicator):
    started, release, stopped = [asyncio.Event() for _ in range(3)]
    metric = _GatedMetric(started, release, stopped)

    async def run(*inputs):
        return await execute_module.a_execute_test_cases(
            test_cases=[
                LLMTestCase(input=value, actual_output="reply")
                for value in inputs
            ],
            metrics=[metric],
            display_config=DisplayConfig(show_indicator=show_indicator),
            cache_config=CacheConfig(write_cache=False),
            async_config=AsyncConfig(max_concurrent=2),
        )

    try:
        with pytest.raises(RuntimeError, match="judge failed"):
            await asyncio.wait_for(run("fails", "in flight"), timeout=5)
        assert (
            stopped.is_set()
        ), "case cleanup must finish before the error returns"

        results = await run("next evaluation")
        assert [result.input for result in results] == ["next evaluation"]
    finally:
        release.set()
        await asyncio.wait_for(stopped.wait(), timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["quiet", "progress", "pairs"])
@pytest.mark.parametrize("throttle", [0, 0.05])
async def test_cancel_during_throttle_drains_queued_cases(mode, throttle):
    from deepeval.evaluate.execute.e2e import _evaluate_test_case_pairs
    from deepeval.test_run import TestRunManager
    from deepeval.tracing.types import TestCaseMetricPair

    queued, release = asyncio.Event(), asyncio.Event()
    cleaning, cleaned = asyncio.Event(), asyncio.Event()
    started = []

    class WaitingExactMatch(ExactMatchMetric):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            # Each new case gets a metric copy before it waits for a slot.
            if started:
                queued.set()

        async def a_measure(self, *args, **kwargs):
            started.append(asyncio.current_task())
            try:
                await release.wait()
                return await super().a_measure(*args, **kwargs)
            finally:
                cleaning.set()
                await release.wait()
                cleaned.set()

    cases = [
        LLMTestCase(
            input=__file__, actual_output=__name__, expected_output=__name__
        )
        for _ in range(16)
    ]
    manager = TestRunManager()
    metrics = [WaitingExactMatch()]
    if mode == "pairs":
        run = _evaluate_test_case_pairs(
            test_case_pairs=[
                TestCaseMetricPair(case, metrics) for case in cases
            ],
            test_run=manager.get_test_run(),
            test_run_manager=manager,
            test_results=[],
            ignore_errors=False,
            skip_on_missing_params=False,
            show_indicator=False,
            verbose_mode=None,
            _use_bar_indicator=True,
            _is_assert_test=False,
            progress=None,
            pbar_id=None,
            throttle_value=throttle,
            max_concurrent=1,
        )
    else:
        run = execute_module.a_execute_test_cases(
            test_cases=cases,
            metrics=metrics,
            test_run_manager=manager,
            display_config=DisplayConfig(show_indicator=mode == "progress"),
            cache_config=CacheConfig(write_cache=False),
            async_config=AsyncConfig(max_concurrent=1, throttle_value=throttle),
        )

    before = asyncio.all_tasks()
    evaluation = asyncio.create_task(run)
    try:
        await asyncio.wait_for(queued.wait(), timeout=5)
        evaluation.cancel()
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        evaluation.cancel()
        done, _ = await asyncio.wait([evaluation], timeout=0.1)
        assert not done
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await evaluation
        assert cleaned.is_set()
    finally:
        pending = asyncio.all_tasks() - before
        release.set()
        if pending:
            await asyncio.wait(pending, timeout=5)
    assert len(started) == 1
    assert started[0].cancelled()
    assert not pending


@pytest.mark.asyncio
async def test_cancel_during_gather_keeps_slot_until_cleanup_finishes():
    from deepeval.evaluate.execute.e2e import _await_test_case_tasks

    slot = asyncio.Semaphore(1)
    cleaning, release = asyncio.Event(), asyncio.Event()

    async def run_case():
        async with slot:
            try:
                await release.wait()
            finally:
                cleaning.set()
                await release.wait()

    case = asyncio.create_task(run_case())
    evaluation = asyncio.create_task(_await_test_case_tasks([case]))
    await asyncio.sleep(0)
    try:
        evaluation.cancel()
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        evaluation.cancel()
        await asyncio.wait([evaluation], timeout=0.1)
        assert slot.locked()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await evaluation
    assert not slot.locked()
    assert case.cancelled()


@pytest.mark.asyncio
async def test_per_task_timeout_async_path(settings):
    """
    Outer, per-task, timeout budget enforced by the async executor via _await_with_outer_deadline.
    Disable inner per-attempt timeout so the outer timeout exceeds first.
    """
    with settings.edit(persist=False):
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 2
        settings.DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE = None
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _SleepyMetric(sleep_s=10)

    async_config = AsyncConfig(max_concurrent=1, throttle_value=0)
    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    with pytest.raises(asyncio.TimeoutError):
        await execute_module.a_execute_test_cases(
            test_cases=[tc],
            metrics=[metric],
            error_config=error_config,
            display_config=display_config,
            cache_config=cache_config,
            async_config=async_config,
        )


def test_per_task_timeout_sync_path(settings):
    """
    Same outer per-task semantics via the sync executor.
    """
    with settings.edit(persist=False):
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 2
        settings.DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE = None
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _SleepyMetric(sleep_s=10)

    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        execute_module.execute_test_cases(
            test_cases=[tc],
            metrics=[metric],
            error_config=error_config,
            display_config=display_config,
            cache_config=cache_config,
        )


@pytest.mark.asyncio
async def test_per_attempt_timeout_async_path(settings):
    """
    Per-attempt timeout enforced inside retry decorator via asyncio.wait_for.
    A larger outer timeout, and a smaller inner timeout ensures Tenacity retries.
    After exhausting attempts, the last attempt's asyncio.TimeoutError is re-raised.
    """
    with settings.edit(persist=False):
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 20
        settings.DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE = 1
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 2

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _PerAttemptTimeoutMetric(sleep_s=10)

    async_config = AsyncConfig(max_concurrent=1, throttle_value=0)
    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    t0 = time.perf_counter()
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        await execute_module.a_execute_test_cases(
            test_cases=[tc],
            metrics=[metric],
            error_config=error_config,
            display_config=display_config,
            cache_config=cache_config,
            async_config=async_config,
        )
    dur = time.perf_counter() - t0

    # Ballpark duration: ~ 1s (first attempt) + backoff (~1.x s) + 1s (second attempt)
    assert 2.0 <= dur <= 6.0


def test_per_attempt_timeout_sync_path(settings):
    """
    Same per-attempt semantics, but through the sync code path that uses
    run_sync_with_timeout inside the retry decorator.
    """
    with settings.edit(persist=False):
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 20
        settings.DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE = 1
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 2

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _PerAttemptTimeoutMetric(sleep_s=10)

    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )
    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)

    def run_sync():
        execute_module.execute_test_cases(
            test_cases=[tc],
            metrics=[metric],
            error_config=error_config,
            display_config=display_config,
            cache_config=cache_config,
        )

    t0 = time.perf_counter()
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        run_sync()
    dur = time.perf_counter() - t0

    assert 2.0 <= dur <= 6.0


@pytest.mark.asyncio
async def test_disable_timeouts_disables_per_task_async(settings):
    with settings.edit(persist=False):
        settings.DEEPEVAL_DISABLE_TIMEOUTS = True
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = (
            0.1  # would normally trip
        )
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _SleepyMetric(sleep_s=0.2)

    async_config = AsyncConfig(max_concurrent=1, throttle_value=0)
    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    # the test itself must not hang
    await asyncio.wait_for(
        execute_module.a_execute_test_cases(
            test_cases=[tc],
            metrics=[metric],
            error_config=error_config,
            display_config=display_config,
            cache_config=cache_config,
            async_config=async_config,
        ),
        timeout=2.0,
    )


def test_disable_timeouts_disables_per_task_sync(settings):
    with settings.edit(persist=False):
        settings.DEEPEVAL_DISABLE_TIMEOUTS = True
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 0.1
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _SleepyMetric(sleep_s=0.2)

    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    execute_module.execute_test_cases(
        test_cases=[tc],
        metrics=[metric],
        error_config=error_config,
        display_config=display_config,
        cache_config=cache_config,
    )


@pytest.mark.asyncio
async def test_disable_timeouts_disables_per_attempt_async(settings):
    with settings.edit(persist=False):
        settings.DEEPEVAL_DISABLE_TIMEOUTS = True
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 5
        settings.DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE = 0.05
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _PerAttemptTimeoutMetric(sleep_s=0.2)

    async_config = AsyncConfig(max_concurrent=1, throttle_value=0)
    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    await asyncio.wait_for(
        execute_module.a_execute_test_cases(
            test_cases=[tc],
            metrics=[metric],
            error_config=error_config,
            display_config=display_config,
            cache_config=cache_config,
            async_config=async_config,
        ),
        timeout=2.0,
    )


def test_disable_timeouts_disables_per_attempt_sync(settings):
    with settings.edit(persist=False):
        settings.DEEPEVAL_DISABLE_TIMEOUTS = True
        settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 5
        settings.DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE = 0.05
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1

    tc = LLMTestCase(input="hello", actual_output="test")
    metric = _PerAttemptTimeoutMetric(sleep_s=0.2)

    display_config = DisplayConfig(show_indicator=False, verbose_mode=False)
    cache_config = CacheConfig(write_cache=False, use_cache=False)
    error_config = ErrorConfig(
        ignore_errors=False, skip_on_missing_params=False
    )

    execute_module.execute_test_cases(
        test_cases=[tc],
        metrics=[metric],
        error_config=error_config,
        display_config=display_config,
        cache_config=cache_config,
    )
