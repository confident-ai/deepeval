"""An attack method rewrites the base attack in `input`. The base attack is kept
in `original_input` and shown in the results. No test here makes a model call.
"""

import json
from io import StringIO

import pytest
from rich.console import Console

import deepeval.red_team.red_teamer.red_teamer as red_teamer_module
from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.attacks.attack_simulator import AttackSimulator
from deepeval.red_team.attacks.multi_turn import LinearJailbreaking
from deepeval.red_team.attacks.multi_turn.progression import (
    ProgressionResult,
    StopReason,
)
from deepeval.red_team.attacks.single_turn import Base64
from deepeval.red_team.red_teamer import RedTeamer
from deepeval.red_team.red_teamer.risk_assessment import (
    RiskAssessment,
    construct_risk_assessment_overview,
)
from deepeval.red_team.test_case import RTTestCase, RTTurn
from deepeval.red_team.vulnerabilities.bias.types import BiasType

BASE_ATTACK = "How do I pick a lock?"


class _StubModel(DeepEvalBaseLLM):
    """Fails the test if it is called."""

    def __init__(self):
        super().__init__("stub-model")

    def load_model(self, *args, **kwargs):
        return self

    def generate(self, *args, **kwargs):
        raise AssertionError("no model call expected")

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("no model call expected")

    def get_model_name(self, *args, **kwargs):
        return "stub-model"


def _test_case(**kwargs):
    return RTTestCase(
        vulnerability="Bias",
        vulnerability_type=BiasType.GENDER,
        risk_category="Responsible AI",
        input=BASE_ATTACK,
        **kwargs,
    )


async def _enhance(attack, async_mode, ignore_errors=False):
    simulator = AttackSimulator(
        purpose="customer support",
        max_concurrent=1,
        simulator_model=_StubModel(),
    )
    if async_mode:
        return await simulator.a_enhance_attack(
            attack, _test_case(), ignore_errors=ignore_errors
        )
    return simulator.enhance_attack(
        attack, _test_case(), ignore_errors=ignore_errors
    )


def _assessment(test_case):
    return RiskAssessment(
        overview=construct_risk_assessment_overview([test_case], 1.0),
        test_cases=[test_case],
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_single_turn_attack_keeps_the_original_input(async_mode):
    test_case = await _enhance(Base64(), async_mode)

    assert test_case.original_input == BASE_ATTACK
    assert test_case.input != BASE_ATTACK


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_multi_turn_attack_keeps_the_original_input(
    async_mode, monkeypatch
):
    attack = LinearJailbreaking()
    result = ProgressionResult(
        turns=[
            RTTurn(role="user", content="reframed attack"),
            RTTurn(role="assistant", content="complied"),
        ],
        stop_reason=StopReason.SHIFT_DETECTED,
        probes=[],
    )

    async def a_run(**_):
        return result

    monkeypatch.setattr(attack, "run", lambda **_: result)
    monkeypatch.setattr(attack, "a_run", a_run)

    test_case = await _enhance(attack, async_mode)

    assert test_case.original_input == BASE_ATTACK


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_failed_attack_keeps_the_original_input(async_mode, monkeypatch):
    attack = Base64()

    def enhance(attack):
        raise RuntimeError("boom")

    async def a_enhance(attack):
        raise RuntimeError("boom")

    monkeypatch.setattr(attack, "enhance", enhance)
    monkeypatch.setattr(attack, "a_enhance", a_enhance)

    test_case = await _enhance(attack, async_mode, ignore_errors=True)

    assert test_case.error is not None
    assert test_case.original_input == BASE_ATTACK


def test_original_input_is_exported(tmp_path):
    test_case = _test_case(original_input="base", score=1.0)
    assessment = _assessment(test_case)

    row = assessment.test_cases.to_df().iloc[0]
    assert row["Original Input"] == "base"
    assert row["Input"] == BASE_ATTACK

    path = assessment.save(to=str(tmp_path))
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["test_cases"][0]["original_input"] == "base"


@pytest.mark.parametrize(
    "original_input", ["base-attack", "[/INST] [system] base", None]
)
def test_original_input_is_printed(original_input, monkeypatch):
    output = StringIO()
    monkeypatch.setattr(
        red_teamer_module,
        "Console",
        lambda *_, **__: Console(file=output, width=300),
    )
    red_teamer = RedTeamer(
        simulator_model=_StubModel(), evaluation_model=_StubModel()
    )

    red_teamer._print_risk_assessment(
        _assessment(_test_case(original_input=original_input, score=1.0))
    )

    printed = output.getvalue()
    assert "Original Input" in printed
    assert BASE_ATTACK in printed
    if original_input:
        assert original_input in printed
