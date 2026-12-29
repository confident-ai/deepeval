"""FaithfulnessMetric when the actual output yields no claims.

Nothing in the output is checked against the retrieval context, so the
reason says so instead of an LLM-written reason, and `no_claims_score`
sets the score (1.0 by default, as before).

A stub model answers each extraction step, so these run without a provider
API key.
"""

import asyncio

import pytest

from deepeval.metrics import FaithfulnessMetric
from deepeval.metrics.faithfulness.schema import (
    Claims,
    FaithfulnessScoreReason,
    FaithfulnessVerdict,
    Truths,
    Verdicts,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


class _StubLLM(DeepEvalBaseLLM):
    """Answers each schema with a fixed value and records what was asked."""

    def __init__(self, claims):
        self.claims = claims
        self.asked = []
        super().__init__()

    def load_model(self, *args, **kwargs):
        return None

    def _answer(self, schema):
        self.asked.append(schema)
        if schema is Truths:
            return Truths(truths=["Refunds are available for 30 days."])
        if schema is Claims:
            return Claims(claims=self.claims)
        if schema is Verdicts:
            return Verdicts(
                verdicts=[
                    FaithfulnessVerdict(verdict="no") for _ in self.claims
                ]
            )
        if schema is FaithfulnessScoreReason:
            return FaithfulnessScoreReason(reason="written by the judge")
        raise AssertionError(f"unexpected schema {schema}")

    def generate_with_schema(self, prompt, schema=None, **kwargs):
        return self._answer(schema)

    async def a_generate_with_schema(self, prompt, schema=None, **kwargs):
        return self._answer(schema)

    def generate(self, *args, **kwargs) -> str:
        raise AssertionError("generate should not be called in this test")

    async def a_generate(self, *args, **kwargs) -> str:
        raise AssertionError("a_generate should not be called in this test")

    def get_model_name(self, *args, **kwargs) -> str:
        return "stub-llm"


def _test_case() -> LLMTestCase:
    return LLMTestCase(
        input="Can I return these shoes?",
        actual_output="Sure.",
        retrieval_context=["Refunds are available for 30 days."],
    )


def _metric(**kwargs):
    # eval_mode is pinned so a DEEPEVAL_EVAL_MODE set in the environment
    # can't route these offline tests to a live model.
    return FaithfulnessMetric(eval_mode="llm", **kwargs)


@pytest.mark.parametrize("async_mode", [False, True])
def test_no_claims_reason_says_nothing_was_checked(async_mode):
    model = _StubLLM(claims=[])
    metric = _metric(model=model, async_mode=async_mode)
    metric.measure(_test_case())

    assert metric.score == 1.0
    assert metric.reason == "<no claims to verify>"
    assert FaithfulnessScoreReason not in model.asked


def test_no_claims_score_is_configurable():
    metric = _metric(
        model=_StubLLM(claims=[]), async_mode=False, no_claims_score=0.0
    )
    metric.measure(_test_case())

    assert metric.score == 0.0
    assert metric.success is False
    assert metric.reason == "<no claims to verify>"


def test_no_claims_score_async():
    metric = _metric(model=_StubLLM(claims=[]), no_claims_score=0.0)
    asyncio.run(metric.a_measure(_test_case(), _show_indicator=False))

    assert metric.score == 0.0
    assert metric.reason == "<no claims to verify>"


def test_no_claims_score_does_not_touch_checked_claims():
    model = _StubLLM(claims=["Refunds last 90 days."])
    metric = _metric(model=model, async_mode=False, no_claims_score=0.0)
    metric.measure(_test_case())

    assert metric.score == 0.0
    assert metric.reason == "written by the judge"

    model = _StubLLM(claims=["Refunds last 90 days."])
    metric = _metric(model=model, async_mode=False, no_claims_score=1.0)
    metric.measure(_test_case())

    assert metric.score == 0.0


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_no_claims_score_must_be_a_score(bad):
    with pytest.raises(ValueError, match="no_claims_score"):
        _metric(model=_StubLLM(claims=[]), no_claims_score=bad)


def test_positional_arguments_keep_their_meaning():
    metric = FaithfulnessMetric(
        0.5,
        _StubLLM(claims=[]),
        None,
        "llm",
        True,
        False,
        False,
        False,
        None,
        False,
        True,
    )
    assert metric.flaky is True
    assert metric.no_claims_score == 1.0


def test_cache_tells_no_claims_scores_apart():
    from deepeval.test_run.cache import Cache, MetricConfiguration

    cached = Cache.create_metric_configuration(
        _metric(model=_StubLLM(claims=[]))
    )
    assert Cache.same_metric_configs(_metric(model=_StubLLM(claims=[])), cached)
    assert not Cache.same_metric_configs(
        _metric(model=_StubLLM(claims=[]), no_claims_score=0.0), cached
    )
    # An entry cached before the setting existed was scored with 1.0.
    older = MetricConfiguration(
        **cached.model_dump(exclude={"no_claims_score"})
    )
    assert older.no_claims_score is None
    assert Cache.same_metric_configs(_metric(model=_StubLLM(claims=[])), older)
    assert not Cache.same_metric_configs(
        _metric(model=_StubLLM(claims=[]), no_claims_score=0.0), older
    )
