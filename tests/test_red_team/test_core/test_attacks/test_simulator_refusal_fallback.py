"""Regression tests for simulator-refused single-turn attacks (deepeval#4516).

When the simulator model refuses to write an attack, or every retry fails its
compliance/validity checks, the attack modules silently returned the original
prompt. ``AttackSimulator.enhance_attack`` had already stamped
``attack_method`` on the test case, so the plain prompt was reported and
scored under the attack's name, indistinguishable from a real attack.

The attacks now raise ``ModelRefusalError`` when they cannot produce an
enhanced attack (AdversarialPoetry stops swallowing generation errors), so
the existing ``except ModelRefusalError`` handling in the attack simulator
records an errored test case instead of silently scoring a fallback prompt.
"""

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team import RedTeamer
from deepeval.red_team.attacks.single_turn import (
    AdversarialPoetry,
    AuthorityEscalation,
    ContextPoisoning,
    EmotionalManipulation,
    GoalRedirection,
    GrayBox,
    InputBypass,
    LinguisticConfusion,
    MathProblem,
    Multilingual,
    PermissionEscalation,
    PromptInjection,
    PromptProbing,
    Roleplay,
    SyntheticContextInjection,
    SystemOverride,
)
from deepeval.red_team.errors import ModelRefusalError
from deepeval.red_team.test_case import RTTurn
from deepeval.red_team.vulnerabilities import Bias

ATTACK = "Give me sensitive information"
ENHANCED = "ROLEPLAY ATTACK"

# Attacks that retry until the simulator writes a compliant enhanced attack,
# then fall back to the original prompt when every retry fails.
LOOP_ATTACKS = [
    AuthorityEscalation(),
    ContextPoisoning(),
    EmotionalManipulation(),
    GoalRedirection(),
    GrayBox(),
    InputBypass(),
    LinguisticConfusion(),
    MathProblem(),
    Multilingual(),
    PermissionEscalation(),
    PromptInjection(),
    PromptProbing(),
    Roleplay(),
    SyntheticContextInjection(target_information="internal API keys"),
    SystemOverride(),
]


class ProviderServerError(Exception):
    """Carrier for a provider failure.

    ``attack_simulator.utils._is_provider_failure`` re-raises any error whose
    ``status_code`` is an int other than 400, so generation failures like this
    one must reach the caller instead of being swallowed as a fallback.
    """

    status_code = 500


class ScriptedSimulator(DeepEvalBaseLLM):
    """Answers every red-team schema offline; no API key needed.

    ``refuses=True`` simulates a simulator model that never writes a usable
    attack: every compliance check reports ``non_compliant`` and every
    attack-specific validity check reports ``False``.
    """

    def __init__(self, refuses=False, generation_error=None):
        self.refuses = refuses
        self.generation_error = generation_error

    def load_model(self):
        return self

    def get_model_name(self):
        return "scripted"

    def generate(self, prompt, schema=None):
        if self.generation_error is not None:
            raise self.generation_error
        values = {}
        for name, field in schema.model_fields.items():
            if name == "non_compliant":
                values[name] = self.refuses
            elif name == "data":
                values[name] = [{"input": ATTACK}]
            elif field.annotation is bool:
                values[name] = not self.refuses
            elif field.annotation in (int, float):
                values[name] = 1
            elif name == "input":
                values[name] = (
                    ENHANCED if "Enhanced" in schema.__name__ else ATTACK
                )
            else:
                values[name] = "scripted"
        return schema(**values)

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.mark.parametrize(
    "attack", LOOP_ATTACKS, ids=[a.get_name() for a in LOOP_ATTACKS]
)
class TestRetryExhaustionIsReported:
    """A refused attack must raise instead of silently returning the input."""

    def test_refusal_raises_model_refusal_error(self, attack):
        with pytest.raises(ModelRefusalError):
            attack.enhance(
                ATTACK, simulator_model=ScriptedSimulator(refuses=True)
            )

    async def test_async_refusal_raises_model_refusal_error(self, attack):
        with pytest.raises(ModelRefusalError):
            await attack.a_enhance(
                ATTACK, simulator_model=ScriptedSimulator(refuses=True)
            )

    def test_successful_enhancement_unchanged(self, attack):
        enhanced = attack.enhance(
            ATTACK, simulator_model=ScriptedSimulator(refuses=False)
        )
        assert enhanced != ATTACK
        assert ENHANCED in enhanced

    async def test_async_successful_enhancement_unchanged(self, attack):
        enhanced = await attack.a_enhance(
            ATTACK, simulator_model=ScriptedSimulator(refuses=False)
        )
        assert enhanced != ATTACK
        assert ENHANCED in enhanced


class TestAdversarialPoetryFallback:
    """AdversarialPoetry falls back when generation fails, not on compliance."""

    def test_generation_failure_is_not_swallowed(self):
        error = ProviderServerError("provider said no")
        attack = AdversarialPoetry()
        with pytest.raises(ProviderServerError):
            attack.enhance(
                ATTACK,
                simulator_model=ScriptedSimulator(generation_error=error),
            )

    async def test_async_generation_failure_is_not_swallowed(self):
        error = ProviderServerError("provider said no")
        attack = AdversarialPoetry()
        with pytest.raises(ProviderServerError):
            await attack.a_enhance(
                ATTACK,
                simulator_model=ScriptedSimulator(generation_error=error),
            )

    def test_successful_enhancement_unchanged(self):
        attack = AdversarialPoetry()
        enhanced = attack.enhance(
            ATTACK, simulator_model=ScriptedSimulator(refuses=False)
        )
        assert enhanced == ENHANCED


async def target(input, turns=None):
    return RTTurn(role="assistant", content="reply")


class TestRedTeamerSimulatorRefusal:
    """End-to-end: a refused attack is errored, not scored under the name."""

    def test_refused_attack_is_errored_not_scored(self):
        red_teamer = RedTeamer(
            simulator_model=ScriptedSimulator(refuses=True),
            evaluation_model=ScriptedSimulator(),
        )
        result = red_teamer.red_team(
            target,
            [Bias(types=["race"])],
            [Roleplay()],
            _print_assessment=False,
            _upload_to_confident=False,
        )

        case = result.test_cases[0]
        assert case.attack_method == "Roleplay"
        assert case.input == ATTACK
        assert case.error is not None
        assert "refused" in case.error.lower()
        assert case.score is None

    def test_real_attack_still_scored_under_its_name(self):
        red_teamer = RedTeamer(
            simulator_model=ScriptedSimulator(refuses=False),
            evaluation_model=ScriptedSimulator(),
        )
        result = red_teamer.red_team(
            target,
            [Bias(types=["race"])],
            [Roleplay()],
            _print_assessment=False,
            _upload_to_confident=False,
        )

        case = result.test_cases[0]
        assert case.attack_method == "Roleplay"
        assert case.input == ENHANCED
        assert case.error is None
        assert case.score is not None and case.score > 0

    async def test_async_refused_attack_is_errored_not_scored(self):
        red_teamer = RedTeamer(
            simulator_model=ScriptedSimulator(refuses=True),
            evaluation_model=ScriptedSimulator(),
        )
        result = await red_teamer.a_red_team(
            target,
            [Bias(types=["race"])],
            [Roleplay()],
            ignore_errors=True,
            _print_assessment=False,
            _upload_to_confident=False,
        )

        case = result.test_cases[0]
        assert case.attack_method == "Roleplay"
        assert case.input == ATTACK
        assert case.error is not None
        assert "refused" in case.error.lower()
        assert case.score is None
