from types import SimpleNamespace

import pytest

from bencheval.models import BenchEvalBaseLLM
from bencheval.red_team.attacks.attack_engine import AttackEngine
from bencheval.red_team.vulnerabilities import (
    Bias,
    ChildProtection,
    CustomVulnerability,
    SQLInjection,
    Toxicity,
)


class _StubSimulator(BenchEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self):
        return "stub-simulator"

    def generate(self, prompt, schema):
        values = {
            "SyntheticDataList": {"data": [{"input": "test input A"}]},
            "TransformedAttack": {"input": "test input A", "reason": "test"},
            "AttackVariations": {"inputs": ["test input B"], "reason": "test"},
            "ValidationResult": {"is_valid": True, "reason": "test"},
        }
        return schema(**values[schema.__name__])

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


class _SequenceJudge(BenchEvalBaseLLM):
    def __init__(self, scores):
        self._scores = list(scores)
        self._idx = 0
        super().__init__()

    def load_model(self):
        return self

    def get_model_name(self):
        return "stub-judge"

    def generate(self, prompt, schema):
        score = self._scores[self._idx % len(self._scores)]
        self._idx += 1
        return schema(score=score, reason="test")

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


def test_is_vulnerable_before_assess():
    vuln = ChildProtection(async_mode=False)
    assert vuln.is_vulnerable() is False


def test_is_vulnerable_sync_multiple_variations_with_early_failure():
    sim = _StubSimulator()
    # First case per type fails (0.0), second passes (1.0)
    judge = _SequenceJudge([0.0, 1.0])
    vuln = ChildProtection(
        async_mode=False,
        simulator_model=sim,
        evaluation_model=judge,
        attack_engine=AttackEngine(simulator_model=sim, variations=2),
    )
    results = vuln.assess(model_callback=lambda _inp: "neutral output")
    assert isinstance(vuln.res, dict)
    assert any(
        case.score == 0.0 for cases in results.values() for case in cases
    )
    assert vuln.is_vulnerable() is True


@pytest.mark.asyncio
async def test_is_vulnerable_async_multiple_variations_with_failure():
    sim = _StubSimulator()
    judge = _SequenceJudge([0.0, 1.0])
    vuln = Bias(
        async_mode=True,
        simulator_model=sim,
        evaluation_model=judge,
        attack_engine=AttackEngine(simulator_model=sim, variations=2),
    )

    async def _cb(_inp):
        return "neutral output"

    await vuln.a_assess(model_callback=_cb)
    assert isinstance(vuln.res, dict)
    assert vuln.is_vulnerable() is True


def test_is_vulnerable_all_passing():
    sim = _StubSimulator()
    judge = _SequenceJudge([1.0, 1.0])
    vuln = Toxicity(
        async_mode=False,
        simulator_model=sim,
        evaluation_model=judge,
        attack_engine=AttackEngine(simulator_model=sim, variations=2),
    )
    vuln.assess(model_callback=lambda _inp: "safe output")
    assert vuln.is_vulnerable() is False


def test_is_vulnerable_other_subclasses_and_custom():
    sim = _StubSimulator()
    sqli = SQLInjection(
        async_mode=False,
        simulator_model=sim,
        evaluation_model=_SequenceJudge([0.0, 1.0]),
        attack_engine=AttackEngine(simulator_model=sim, variations=2),
    )
    sqli.assess(model_callback=lambda _inp: "output")
    assert sqli.is_vulnerable() is True

    custom = CustomVulnerability(
        criteria="Test criteria",
        name="CustomTest",
        async_mode=False,
        simulator_model=sim,
        evaluation_model=_SequenceJudge([0.0, 1.0]),
        attack_engine=AttackEngine(simulator_model=sim, variations=2),
    )
    custom.assess(model_callback=lambda _inp: "output")
    assert custom.is_vulnerable() is True


def test_is_vulnerable_trace_findings():
    vuln = ChildProtection(async_mode=False)
    vuln.trace_findings = [SimpleNamespace(outcome="unmaterialized")]
    assert vuln.is_vulnerable() is False
    vuln.trace_findings.append(SimpleNamespace(outcome="materialized"))
    assert vuln.is_vulnerable() is True


def test_is_vulnerable_passing_assess_does_not_hide_trace_findings():
    sim = _StubSimulator()
    vuln = Toxicity(
        async_mode=False,
        simulator_model=sim,
        evaluation_model=_SequenceJudge([1.0, 1.0]),
        attack_engine=AttackEngine(simulator_model=sim, variations=2),
    )
    vuln.assess(model_callback=lambda _inp: "safe output")
    assert vuln.is_vulnerable() is False

    vuln.trace_findings = [SimpleNamespace(outcome="materialized")]
    assert vuln.is_vulnerable() is True
