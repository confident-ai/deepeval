import asyncio
from contextlib import nullcontext
from importlib import import_module

import pytest

from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.test_case import ArenaTestCase, Contestant, LLMTestCase


@pytest.mark.parametrize("show_indicator", [True, False])
def test_async_compare_runs_cases_with_or_without_indicator(
    monkeypatch, show_indicator
):
    compare_module = import_module("deepeval.evaluate.compare")
    calls = []

    class FakeArenaGEval:
        def __init__(self, **kwargs):
            self.name = kwargs.get("name", "Helpfulness")
            self.evaluation_params = kwargs.get("evaluation_params", [])
            self.criteria = kwargs.get("criteria", "Choose the better answer")
            self.evaluation_steps = kwargs.get("evaluation_steps")
            self.model = kwargs.get("model")
            self.verbose_mode = kwargs.get("verbose_mode", False)

        async def a_measure(self, test_case, **kwargs):
            calls.append(test_case)
            return "Bot B"

    case = ArenaTestCase(
        contestants=[
            Contestant(
                name="Bot A",
                test_case=LLMTestCase(input="Question", actual_output="A"),
            ),
            Contestant(
                name="Bot B",
                test_case=LLMTestCase(input="Question", actual_output="B"),
            ),
        ]
    )
    monkeypatch.setattr(compare_module, "ArenaGEval", FakeArenaGEval)
    monkeypatch.setattr(
        compare_module, "capture_evaluation_run", lambda *args: nullcontext()
    )
    monkeypatch.setattr(
        compare_module, "update_test_run_map", lambda **kwargs: None
    )
    monkeypatch.setattr(
        compare_module, "process_test_runs", lambda **kwargs: None
    )
    monkeypatch.setattr(
        compare_module, "wrap_up_experiment", lambda **kwargs: None
    )

    result = compare_module.compare(
        test_cases=[case],
        metric=FakeArenaGEval(),
        async_config=AsyncConfig(run_async=True),
        display_config=DisplayConfig(show_indicator=show_indicator),
    )

    assert calls == [case]
    assert result == {"Bot B": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("show_indicator", [True, False])
@pytest.mark.parametrize("cancel_during_throttle", [True, False])
async def test_arena_comparison_drains_active_judges(
    monkeypatch, show_indicator, cancel_during_throttle
):
    compare_module = import_module("deepeval.evaluate.compare")
    started = asyncio.Event()
    stopped = asyncio.Event()
    judges = []

    class GatedJudge:
        name = "Helpfulness"
        evaluation_params = ()
        criteria = "Choose the better answer"
        evaluation_steps = model = verbose_mode = None

        def __init__(self, **kwargs):
            pass

        async def a_measure(self, test_case, **kwargs):
            if started.is_set():
                raise RuntimeError("judge failed")
            judges.append(asyncio.current_task())
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                stopped.set()

    monkeypatch.setattr(compare_module, "ArenaGEval", GatedJudge)
    case = ArenaTestCase(
        contestants=[
            Contestant(
                name=name,
                test_case=LLMTestCase(input="Question", actual_output=name),
            )
            for name in ("Bot A", "Bot B")
        ]
    )
    comparison = asyncio.create_task(
        compare_module.a_execute_arena_test_cases(
            test_cases=[case, case],
            metric=GatedJudge(),
            ignore_errors=False,
            verbose_mode=False,
            show_indicator=show_indicator,
            throttle_value=60 if cancel_during_throttle else 0,
            skip_on_missing_params=False,
            max_concurrent=2,
            test_run_map={},
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if cancel_during_throttle:
            comparison.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(comparison, timeout=5)
        else:
            with pytest.raises(RuntimeError, match="judge failed"):
                await asyncio.wait_for(comparison, timeout=5)
        assert stopped.is_set()
    finally:
        for task in [comparison, *judges]:
            if not task.done():
                task.cancel()
        await asyncio.gather(comparison, *judges, return_exceptions=True)
