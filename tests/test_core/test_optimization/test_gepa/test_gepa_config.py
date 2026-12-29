import random

import pytest

from tests.test_core.stubs import StubScoringAdapter, _DummyRewriter
from deepeval.prompt.prompt import Prompt
from deepeval.optimizer.algorithms import GEPA
from deepeval.optimizer.policies import TieBreaker


def test_gepa_defaults_sanity():
    """
    Basic sanity check on GEPA defaults.
    """
    gepa = GEPA()

    # Core iteration & minibatch defaults
    assert gepa.iterations == 5
    assert gepa.minibatch_size == 8

    # Pareto split
    assert gepa.pareto_size == 3

    # Tie handling
    assert gepa.tie_breaker == TieBreaker.PREFER_CHILD

    # Random seed default (should be set to time-based seed)
    assert isinstance(gepa.random_seed, int)


def test_gepa_random_seed_none_uses_time_based_seed():
    """
    If random_seed is None, GEPA should use a time-based seed.
    """
    gepa = GEPA(
        iterations=1,
        minibatch_size=1,
        pareto_size=1,
        random_seed=None,
    )
    assert isinstance(gepa.random_seed, int)
    # We don't know the exact value, but it should not be None
    # and it should not fall back to 0.
    assert gepa.random_seed is not None
    assert gepa.random_seed != 0


def test_gepa_random_seed_preserves_explicit_value():
    """
    When an explicit random_seed is provided (including 0),
    it should be preserved.
    """
    gepa = GEPA(random_seed=123)
    assert gepa.random_seed == 123

    gepa_zero = GEPA(random_seed=0)
    assert gepa_zero.random_seed == 0


def test_gepa_tie_breaker_defaults_and_alias():
    """
    GEPA should expose its tie breaker enum and default policy.
    """
    gepa = GEPA()

    # The alias is kept for user ergonomics.
    assert GEPA.TieBreaker is TieBreaker

    # Default tie breaker should be PREFER_CHILD.
    assert gepa.tie_breaker == TieBreaker.PREFER_CHILD


def test_gepa_accepts_non_default_tie_breaker():
    """
    Users should be able to select a non-default tie breaker policy.
    """
    gepa = GEPA(tie_breaker=TieBreaker.RANDOM)
    assert gepa.tie_breaker == TieBreaker.RANDOM


def test_gepa_field_bounds_validated():
    """
    GEPA should reject out of range values.
    """
    # iterations must be >= 1
    with pytest.raises(ValueError):
        GEPA(iterations=0)

    # pareto_size must be >= 1
    with pytest.raises(ValueError):
        GEPA(pareto_size=0)

    # minibatch_size must be >= 1
    with pytest.raises(ValueError):
        GEPA(minibatch_size=0)


@pytest.mark.asyncio
async def test_explicit_seed_replays_split_and_minibatch_on_reuse():
    scorer = StubScoringAdapter()
    runner = GEPA(
        iterations=1,
        pareto_size=2,
        minibatch_size=3,
        random_seed=0,
        scorer=scorer,
    )
    runner._rewriter = _DummyRewriter()
    rng = runner.random_state
    prompt = Prompt(text_template="base")
    goldens = [object() for _ in range(8)]

    runner.execute(prompt, goldens)
    await runner.a_execute(prompt, goldens)

    assert runner.random_state is rng
    assert scorer.a_pareto_calls[0][1] == scorer.pareto_calls[0][1]
    assert scorer.a_feedback_calls[0][2] == scorer.feedback_calls[0][2]


def test_reset_state_preserves_unseeded_and_caller_supplied_rngs():
    custom = GEPA(random_seed=0)
    custom.random_state = random.Random(42)

    for runner in (GEPA(), custom):
        rng = runner.random_state
        rng.random()
        state = rng.getstate()
        runner.reset_state()

        assert runner.random_state is rng
        assert rng.getstate() == state
