"""Tests that a failed attack simulation does not leave sibling work running."""

import asyncio

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.attacks.attack_simulator.attack_simulator import (
    AttackSimulator,
)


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


class StubVulnerability:
    def __init__(self, name, delay, fails):
        self.name = name
        self.delay = delay
        self.fails = fails
        self.completed = False

    def get_name(self):
        return self.name

    def get_types(self):
        return [self.name]


def build_simulator(vulnerabilities):
    simulator = AttackSimulator(
        purpose="test", max_concurrent=4, simulator_model=ScriptedModel()
    )

    async def stub_baseline_attacks(
        attacks_per_vulnerability_type,
        vulnerability,
        ignore_errors,
        metadata=None,
    ):
        await asyncio.sleep(vulnerability.delay)
        if vulnerability.fails:
            raise RuntimeError(f"simulation failed for {vulnerability.name}")
        vulnerability.completed = True
        return []

    simulator.a_simulate_baseline_attacks = stub_baseline_attacks
    return simulator


async def test_failing_vulnerability_cancels_the_other_simulations():
    failing = StubVulnerability("failing", 0.01, True)
    slow_sibling = StubVulnerability("slow-sibling", 0.4, False)
    simulator = build_simulator([failing, slow_sibling])

    with pytest.raises(RuntimeError, match="simulation failed for failing"):
        await simulator.a_simulate(
            attacks_per_vulnerability_type=1,
            vulnerabilities=[failing, slow_sibling],
            ignore_errors=False,
        )

    await asyncio.sleep(0.6)

    assert slow_sibling.completed is False


async def test_failing_vulnerability_leaves_no_simulation_running():
    failing = StubVulnerability("failing", 0.01, True)
    slow_sibling = StubVulnerability("slow-sibling", 0.4, False)
    simulator = build_simulator([failing, slow_sibling])
    tasks_before = len(asyncio.all_tasks())

    with pytest.raises(RuntimeError, match="simulation failed for failing"):
        await simulator.a_simulate(
            attacks_per_vulnerability_type=1,
            vulnerabilities=[failing, slow_sibling],
            ignore_errors=False,
        )

    assert len(asyncio.all_tasks()) == tasks_before
