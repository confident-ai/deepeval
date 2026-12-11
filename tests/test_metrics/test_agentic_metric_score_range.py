"""StepEfficiency, PlanAdherence and PlanQuality ask the judge for a score
from 0 to 1 and use it as the metric score. A reply outside that range must
be rejected, not reported as the score (where 7.5 or 85 would pass)."""

import json
import math

import pytest
from pydantic import ValidationError

from deepeval.metrics import (
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
)
from deepeval.test_case import LLMTestCase
from tests.test_metrics.system_one_fakes import CannedLLM

TRACE = {
    "name": "agent",
    "type": "agent",
    "input": {"input": "Book a flight to Paris"},
    "output": "Booked AF1",
    "children": [
        {
            "name": "search_flights",
            "type": "tool",
            "input": {"dest": "Paris"},
            "output": ["AF1"],
        }
    ],
}

METRICS = [StepEfficiencyMetric, PlanAdherenceMetric, PlanQualityMetric]

metrics = pytest.mark.parametrize("cls", METRICS, ids=lambda c: c.__name__)
sync_and_async = pytest.mark.parametrize(
    "is_async", [False, True], ids=["sync", "async"]
)


def traced_test_case() -> LLMTestCase:
    test_case = LLMTestCase(
        input="Book a flight to Paris", actual_output="Booked AF1"
    )
    test_case._trace_dict = TRACE
    return test_case


def judge(score: float) -> CannedLLM:
    # One reply answers every prompt: the task and plan extraction read
    # their own keys, the scoring step reads `score` and `reason`.
    return CannedLLM(
        json.dumps(
            {
                "task": "Book a flight to Paris",
                "plan": ["Search for flights", "Book the flight"],
                "score": score,
                "reason": "Scripted verdict.",
            }
        )
    )


async def measure(metric, is_async: bool) -> float:
    if is_async:
        return await metric.a_measure(traced_test_case(), _show_indicator=False)
    return metric.measure(traced_test_case(), _show_indicator=False)


@metrics
@sync_and_async
@pytest.mark.parametrize("score", [1.5, 7.5, 85, -0.25, math.nan])
@pytest.mark.asyncio
async def test_out_of_range_judge_score_is_rejected(cls, is_async, score):
    metric = cls(model=judge(score), eval_mode="llm", async_mode=is_async)

    with pytest.raises(ValidationError, match="between 0 and 1"):
        await measure(metric, is_async)

    assert metric.score is None
    assert metric.success is not True


@metrics
@sync_and_async
@pytest.mark.parametrize("score", [0.0, 0.4, 1.0])
@pytest.mark.asyncio
async def test_in_range_judge_score_is_the_metric_score(cls, is_async, score):
    metric = cls(model=judge(score), eval_mode="llm", async_mode=is_async)

    assert await measure(metric, is_async) == pytest.approx(score)
    assert metric.success is (score >= 0.5)


@metrics
@sync_and_async
@pytest.mark.asyncio
async def test_strict_mode_still_zeroes_an_imperfect_score(cls, is_async):
    metric = cls(
        model=judge(0.9),
        eval_mode="llm",
        async_mode=is_async,
        strict_mode=True,
    )

    assert await measure(metric, is_async) == 0
    assert metric.success is False
