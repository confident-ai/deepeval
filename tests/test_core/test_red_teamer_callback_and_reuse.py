import functools
from unittest.mock import AsyncMock, MagicMock

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.red_teamer.red_teamer import RedTeamer
from deepeval.red_team.test_case import RTTestCase
from deepeval.red_team.vulnerabilities import Bias
from deepeval.red_team.vulnerabilities.bias.types import BiasType


class _DummyLLM(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        return "safe response"

    async def a_generate(self, prompt: str, schema=None):
        return "async safe response"

    def get_model_name(self) -> str:
        return "dummy-llm"


def _make_red_teamer(async_mode: bool) -> RedTeamer:
    llm = _DummyLLM()
    rt = RedTeamer(
        simulator_model=llm,
        evaluation_model=llm,
        async_mode=async_mode,
    )
    sample_case = RTTestCase(
        vulnerability="Bias",
        vulnerability_type=BiasType.GENDER,
        attack_method="Prompt Injection",
        input="test prompt",
    )
    rt.attack_simulator.simulate = MagicMock(return_value=[sample_case])
    rt.attack_simulator.a_simulate = AsyncMock(return_value=[sample_case])

    def _fake_eval(
        model_callback,
        vulnerabilities,
        vulnerability_type,
        simulated_test_cases,
        ignore_errors,
    ):
        for tc in simulated_test_cases:
            turn = model_callback(tc.input)
            tc.actual_output = turn.content
            tc.score = 1
        return simulated_test_cases

    async def _fake_a_eval(
        model_callback,
        vulnerabilities,
        vulnerability_type,
        simulated_test_cases,
        ignore_errors,
        semaphore,
    ):
        for tc in simulated_test_cases:
            turn = await model_callback(tc.input)
            tc.actual_output = turn.content
            tc.score = 1
        return simulated_test_cases

    rt._evaluate_vulnerability_type = _fake_eval
    rt._a_evaluate_vulnerability_type = _fake_a_eval
    return rt


def test_red_team_reuse_simulated_test_cases_on_fresh_instance_does_not_crash():
    rt = _make_red_teamer(async_mode=False)

    assessment = rt.red_team(
        model_callback=lambda x: "safe",
        vulnerabilities=[Bias(types=["gender"])],
        reuse_simulated_test_cases=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )

    assert len(assessment.test_cases) == 1
    assert assessment.test_cases[0].actual_output == "safe"
    rt.attack_simulator.simulate.assert_called_once()

    second = rt.red_team(
        model_callback=lambda x: "safe 2",
        vulnerabilities=[Bias(types=["gender"])],
        reuse_simulated_test_cases=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert second.test_cases[0].actual_output == "safe 2"
    rt.attack_simulator.simulate.assert_called_once()


@pytest.mark.asyncio
async def test_a_red_team_reuse_simulated_test_cases_on_fresh_instance_does_not_crash():
    rt = _make_red_teamer(async_mode=True)

    async def _async_cb(x):
        return "safe async"

    assessment = await rt.a_red_team(
        model_callback=_async_cb,
        vulnerabilities=[Bias(types=["gender"])],
        reuse_simulated_test_cases=True,
        _print_assessment=False,
        _upload_to_confident=False,
    )

    assert len(assessment.test_cases) == 1
    assert assessment.test_cases[0].actual_output == "safe async"
    rt.attack_simulator.a_simulate.assert_awaited_once()


def test_red_team_validates_callback_before_wrapping():
    rt_async = _make_red_teamer(async_mode=True)
    with pytest.raises(ValueError, match="async callback function"):
        rt_async.red_team(
            model_callback=lambda x: "sync",
            vulnerabilities=[Bias(types=["gender"])],
            _print_assessment=False,
            _upload_to_confident=False,
        )

    rt_sync = _make_red_teamer(async_mode=False)

    async def _async_cb(x):
        return "async"

    with pytest.raises(ValueError, match="sync callback function"):
        rt_sync.red_team(
            model_callback=_async_cb,
            vulnerabilities=[Bias(types=["gender"])],
            _print_assessment=False,
            _upload_to_confident=False,
        )


@pytest.mark.asyncio
async def test_a_red_team_works_when_red_teamer_initialized_with_async_mode_false():
    rt = _make_red_teamer(async_mode=False)

    async def _async_cb(x):
        return "awaited ok"

    assessment = await rt.a_red_team(
        model_callback=_async_cb,
        vulnerabilities=[Bias(types=["gender"])],
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert assessment.test_cases[0].actual_output == "awaited ok"

    llm_assessment = await rt.a_red_team(
        model_callback=_DummyLLM(),
        vulnerabilities=[Bias(types=["gender"])],
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert llm_assessment.test_cases[0].actual_output == "async safe response"

    with pytest.raises(ValueError, match="async callback function"):
        await rt.a_red_team(
            model_callback=lambda x: "sync",
            vulnerabilities=[Bias(types=["gender"])],
            _print_assessment=False,
            _upload_to_confident=False,
        )


@pytest.mark.asyncio
async def test_a_red_team_accepts_async_callable_objects_and_partials():
    class _AsyncCallable:
        async def __call__(self, x):
            return f"callable:{x}"

    class _SyncCallable:
        def __call__(self, x):
            return f"sync:{x}"

    async def _prefixed(prefix, x):
        return f"{prefix}:{x}"

    rt = _make_red_teamer(async_mode=True)

    callable_assessment = await rt.a_red_team(
        model_callback=_AsyncCallable(),
        vulnerabilities=[Bias(types=["gender"])],
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert callable_assessment.test_cases[0].actual_output == (
        "callable:test prompt"
    )

    partial_assessment = await rt.a_red_team(
        model_callback=functools.partial(_prefixed, "partial"),
        vulnerabilities=[Bias(types=["gender"])],
        _print_assessment=False,
        _upload_to_confident=False,
    )
    assert partial_assessment.test_cases[0].actual_output == (
        "partial:test prompt"
    )

    with pytest.raises(ValueError, match="async callback function"):
        await rt.a_red_team(
            model_callback=_SyncCallable(),
            vulnerabilities=[Bias(types=["gender"])],
            _print_assessment=False,
            _upload_to_confident=False,
        )

    rt_sync = _make_red_teamer(async_mode=False)
    with pytest.raises(ValueError, match="sync callback function"):
        rt_sync.red_team(
            model_callback=_AsyncCallable(),
            vulnerabilities=[Bias(types=["gender"])],
            _print_assessment=False,
            _upload_to_confident=False,
        )
