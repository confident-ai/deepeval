import asyncio
from types import SimpleNamespace

import pytest

from deepeval.metrics.indicator import (
    classify_with_indicator,
    measure_metrics_with_indicator,
)
from deepeval.test_case import LLMTestCase


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["metric", "classifier"])
@pytest.mark.parametrize("show_indicator", [False, True])
@pytest.mark.parametrize(
    "mode", ["failure", "cancel", "disconnect", "ignore", "queued", "caller"]
)
async def test_sibling_evaluator_cleanup(kind, show_indicator, mode):
    started = asyncio.Event()
    release = asyncio.Event()
    cleaned = asyncio.Event()
    peers = []
    reported = []
    error = RuntimeError("judge failed")

    async def slow(*args, **kwargs):
        peers.append(asyncio.current_task())
        started.set()
        try:
            await release.wait()
        finally:
            if mode == "disconnect":
                batch.cancel()
            await asyncio.sleep(0)
            cleaned.set()

    async def fail(*args, **kwargs):
        await started.wait()
        if mode == "caller":
            await release.wait()
        if mode == "cancel":
            raise asyncio.CancelledError
        if mode == "ignore":
            release.set()
        raise error

    def evaluator(name, run):
        return SimpleNamespace(
            __name__=name,
            a_measure=run,
            a_classify=run,
            evaluation_model=None,
            async_mode=True,
            strict_mode=False,
        )

    workers = [evaluator("slow", slow), evaluator("fail", fail)]
    options = dict(
        test_case=LLMTestCase(input="q", actual_output="a"),
        cached_test_case=None,
        ignore_errors=mode == "ignore",
        show_indicator=show_indicator,
    )
    if kind == "metric":
        run = measure_metrics_with_indicator(
            metrics=workers,
            skip_on_missing_params=False,
            on_metric_measured=reported.append,
            **options,
        )
    else:
        run = classify_with_indicator(classifiers=workers, **options)

    batch = asyncio.create_task(run)
    try:
        if mode == "queued":
            # The batch has scheduled the workers but neither has run yet.
            await asyncio.sleep(0)
            assert not started.is_set()
            batch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await batch
            assert not started.is_set()
            assert not reported
            return
        if mode == "caller":
            await started.wait()
            batch.cancel()
        if mode == "ignore":
            await asyncio.wait_for(batch, timeout=5)
            assert workers[1].error == str(error)
        elif mode == "failure":
            with pytest.raises(RuntimeError) as exc:
                await asyncio.wait_for(batch, timeout=5)
            assert exc.value is error
        else:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(batch, timeout=5)
        if kind == "metric" and mode == "ignore":
            assert sorted(m.__name__ for m in reported) == ["fail", "slow"]
        else:
            assert not reported
        assert cleaned.is_set()
        assert peers[0].done()
    finally:
        release.set()
        await asyncio.gather(*peers, return_exceptions=True)
