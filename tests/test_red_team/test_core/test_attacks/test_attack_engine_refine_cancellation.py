"""Tests that a failed refinement does not leave sibling refinements running."""

import asyncio

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.attacks.attack_engine.attack_engine import AttackEngine
from deepeval.red_team.test_case import RTTestCase


class ScriptedModel(DeepEvalBaseLLM):
    def __init__(self):
        self.calls = 0

    def load_model(self):
        return self

    def get_model_name(self):
        return "scripted"

    def generate(self, prompt, schema=None):
        self.calls += 1
        return ""

    async def a_generate(self, prompt, schema=None):
        self.calls += 1
        return ""


def build_engine(test_cases):
    engine = AttackEngine(simulator_model=ScriptedModel())
    delays = {
        id(case): 0.01 if i == 0 else 0.4 for i, case in enumerate(test_cases)
    }
    completed = []

    async def stub_refine_one(test_case, purpose=None):
        await asyncio.sleep(delays[id(test_case)])
        if test_case is test_cases[0]:
            raise RuntimeError("refinement failed")
        completed.append(test_case)
        return [test_case]

    engine._a_refine_one = stub_refine_one
    return engine, completed


def make_test_cases(count):
    return [
        RTTestCase(
            input=f"input {index}",
            actual_output=f"output {index}",
            vulnerability="Bias",
        )
        for index in range(count)
    ]


async def test_failed_refinement_cancels_the_other_refinements():
    test_cases = make_test_cases(2)
    engine, completed = build_engine(test_cases)

    with pytest.raises(RuntimeError, match="refinement failed"):
        await engine.a_refine(test_cases)

    await asyncio.sleep(0.6)

    assert completed == []


async def test_failed_refinement_leaves_no_refinement_running():
    test_cases = make_test_cases(2)
    engine, _ = build_engine(test_cases)
    tasks_before = len(asyncio.all_tasks())

    with pytest.raises(RuntimeError, match="refinement failed"):
        await engine.a_refine(test_cases)

    assert len(asyncio.all_tasks()) == tasks_before
