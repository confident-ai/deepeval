import time
import asyncio
import importlib
import os
import pytest

from bencheval.evaluate.evaluate import evaluate as run_evaluate
from bencheval.evaluate.configs import AsyncConfig, CacheConfig, ErrorConfig
from bencheval.evaluate.execute import _a_execute_conversational_test_cases
from bencheval.test_case import ConversationalTestCase, Turn
from bencheval.test_run.test_run import TestRun, TestRunManager
from bencheval.metrics.conversational_g_eval.conversational_g_eval import (
    ConversationalGEval,
)
from bencheval.models.llms.openai_model import OpenAIModel

exec_mod = importlib.import_module("bencheval.evaluate.execute")
_e2e_mod = importlib.import_module("bencheval.evaluate.execute.e2e")
pytestmark = pytest.mark.skipif(
    os.getenv("OPENAI_API_KEY") is None
    or not os.getenv("OPENAI_API_KEY").strip(),
    reason="needs OPENAI_API_KEY",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("ignore_errors", [True, False])
async def test_conversational_async_persists_metric_on_cancel(
    monkeypatch, ignore_errors
):
    """
    Even if the test-case coroutine is cancelled (e.g., by a gather/outer timeout),
    _a_execute_conversational_test_cases must still persist MetricData and update the TestRun.
    """

    # build a normal metric instance, then patch its a_measure to hang
    metric = ConversationalGEval(
        name="Coherence",
        criteria="The assistant should respond coherently.",
        model=OpenAIModel(model="gpt-5"),
        async_mode=False,  # ensure sync path
    )

    async def sleepy_a_measure(*args, **kwargs):
        # simulate a provider call that takes too long
        await asyncio.sleep(3600)

    monkeypatch.setattr(metric, "a_measure", sleepy_a_measure, raising=True)

    trm = TestRunManager()
    tr = TestRun(identifier="persist-on-cancel")
    trm.set_test_run(tr)

    test_case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="ping"),
            Turn(role="assistant", content="pong"),
        ]
    )
    metrics = [metric]

    # run the LLM async case but cut it off quickly
    # the test results should still be recorded and the test case should be counted
    coroutine = asyncio.wait_for(
        _a_execute_conversational_test_cases(
            metrics=metrics,
            test_case=test_case,
            test_run_manager=trm,
            test_results=[],
            count=0,
            ignore_errors=ignore_errors,
            skip_on_missing_params=False,
            show_indicator=False,  # avoid Rich progress noise in CI
            _use_bar_indicator=False,
            _is_assert_test=False,
            progress=None,
            pbar_id=None,
        ),
        timeout=0.05,  # this is what cancels the run fast for our timeout
    )

    if ignore_errors:
        await coroutine
    else:
        with pytest.raises(asyncio.TimeoutError):
            await coroutine

    # assert the test run has one case with one metric recorded as errored
    recorded = trm.get_test_run()
    assert recorded is not None
    assert len(recorded.conversational_test_cases) == 1

    tc = recorded.conversational_test_cases[0]
    assert tc.metrics_data is not None and len(tc.metrics_data) == 1

    md = tc.metrics_data[0]
    # error and success=False should be set by safe_a_measure
    assert md.error
    assert md.success is False


@pytest.mark.filterwarnings("ignore::pytest.PytestCollectionWarning")
def test_conversational_sync_persists_metric_on_timeout_ignore_errors_true(
    monkeypatch, settings
):
    """Sync conversational path: when ignore_errors=True, a timeout should not raise,
    but the test case must still be persisted with the metric marked as errored.
    """
    # configure a quick timeout window
    with settings.edit(persist=False):
        # ensure we don't rely on SDK retries and we keep the runner simple
        settings.BENCHEVAL_SDK_RETRY_PROVIDERS = []
        settings.BENCHEVAL_RETRY_MAX_ATTEMPTS = 1
        # cut the outer budget so run_sync_with_timeout triggers
        settings.BENCHEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 0.05

    # Metric whose sync path blocks
    metric = ConversationalGEval(
        name="Coherence",
        criteria="The assistant should respond coherently.",
        model=OpenAIModel(model="gpt-5"),
        async_mode=False,  # ensure sync path
    )

    def sleepy_measure(*args, **kwargs):
        # simulate a stuck provider call
        # this timeout must be marger thatn our configured BENCHEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE
        time.sleep(10)

    # patch sync path
    monkeypatch.setattr(metric, "measure", sleepy_measure, raising=True)

    trm = TestRunManager()
    trm.save_to_disk = False  # prevents the need for hidden .bencheval dir and avoids disk writes
    tr = TestRun(identifier="persist-on-timeout-sync")
    trm.set_test_run(tr)

    # patch in our own TestRunManager so we can inspect persisted results
    monkeypatch.setattr(
        _e2e_mod,
        "global_test_run_manager",
        trm,
        raising=True,
    )

    # build the test case and run the sync flow
    case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="ping"),
            Turn(role="assistant", content="pong"),
        ]
    )

    # run_async=False ensures we go down sync codepath
    # cache_config=CacheConfig(write_cache=False) required to avoid reading from hidden dir
    run_evaluate(
        [case],
        metrics=[metric],
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=True),
        cache_config=CacheConfig(write_cache=False),
    )

    # assert the case was persisted despite the timeout
    recorded = trm.get_test_run()
    assert recorded is not None
    assert len(recorded.conversational_test_cases) == 1

    tc = recorded.conversational_test_cases[0]
    assert tc.metrics_data is not None and len(tc.metrics_data) == 1

    md = tc.metrics_data[0]
    assert (md.success is False and md.error) or (md.success is None)


@pytest.mark.filterwarnings("ignore::pytest.PytestCollectionWarning")
def test_conversational_sync_persists_metric_on_timeout_ignore_errors_false(
    monkeypatch, settings
):
    """Sync conversational path: when ignore_errors=False, we should raise TimeoutError
    after marking the metric; the test case must still be persisted."""
    # configure a quick timeout window
    with settings.edit(persist=False):
        # ensure we don't rely on SDK retries and we keep the runner simple
        settings.BENCHEVAL_SDK_RETRY_PROVIDERS = []
        settings.BENCHEVAL_RETRY_MAX_ATTEMPTS = 1
        # cut the outer budget so run_sync_with_timeout triggers
        settings.BENCHEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE = 0.05

    # Metric whose sync path blocks
    metric = ConversationalGEval(
        name="Coherence",
        criteria="The assistant should respond coherently.",
        model=OpenAIModel(model="gpt-5"),
        async_mode=False,  # ensure sync path
    )

    def sleepy_measure(*args, **kwargs):
        # simulate a stuck provider call
        # this timeout must be marger thatn our configured BENCHEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE
        time.sleep(10)

    # patch sync path
    monkeypatch.setattr(metric, "measure", sleepy_measure, raising=True)

    trm = TestRunManager()
    trm.save_to_disk = False  # prevents the need for hidden .bencheval dir and avoids disk writes
    tr = TestRun(identifier="persist-on-timeout-sync")
    trm.set_test_run(tr)

    # patch in our own TestRunManager so we can inspect persisted results
    monkeypatch.setattr(
        _e2e_mod,
        "global_test_run_manager",
        trm,
        raising=True,
    )

    # build the test case and run the sync flow
    case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="ping"),
            Turn(role="assistant", content="pong"),
        ]
    )

    with pytest.raises(asyncio.TimeoutError):
        # run_async=False ensures we go down sync codepath
        # cache_config=CacheConfig(write_cache=False) required to avoid reading from hidden dir
        run_evaluate(
            [case],
            metrics=[metric],
            async_config=AsyncConfig(run_async=False),
            error_config=ErrorConfig(ignore_errors=False),
            cache_config=CacheConfig(write_cache=False),
        )

    # assert the case was persisted despite the timeout
    recorded = trm.get_test_run()
    assert recorded is not None
    assert len(recorded.conversational_test_cases) == 1

    tc = recorded.conversational_test_cases[0]
    assert tc.metrics_data is not None and len(tc.metrics_data) == 1

    md = tc.metrics_data[0]
    assert (md.success is False and md.error) or (md.success is None)
