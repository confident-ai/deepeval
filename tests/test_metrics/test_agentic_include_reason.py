import asyncio
import json
from typing import Any

import pytest

from deepeval.metrics import (
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


class AgenticJudge(DeepEvalBaseLLM):
    def __init__(self, raw_json, empty_plan=False):
        self.raw_json = raw_json
        self.empty_plan = empty_plan
        self.sync_calls = 0
        self.async_calls = 0
        super().__init__("agentic-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "agentic-judge"

    def reply(self, schema):
        name = schema.__name__
        if name == "TaskAndOutcome":
            data = {"task": "Book a table", "outcome": "Table booked"}
        elif name == "Task":
            data = {"task": "Book a table"}
        elif name == "AgentPlan":
            data = {"plan": [] if self.empty_plan else ["Book a table"]}
        elif name == "TaskCompletionVerdict":
            data = {"verdict": 0.8, "reason": "Judge explanation"}
        else:
            assert name in {
                "EfficiencyVerdict",
                "PlanQualityScore",
                "PlanAdherenceScore",
            }
            data = {"score": 0.8, "reason": "Judge explanation"}
        return json.dumps(data) if self.raw_json else schema(**data)

    def generate(self, prompt, schema) -> Any:
        self.sync_calls += 1
        return self.reply(schema)

    async def a_generate(self, prompt, schema) -> Any:
        self.async_calls += 1
        return self.reply(schema)


METRICS = [
    TaskCompletionMetric,
    StepEfficiencyMetric,
    PlanQualityMetric,
    PlanAdherenceMetric,
]


def run_metric(metric, mode):
    test_case = LLMTestCase(input="Book a table", actual_output="Table booked")
    test_case._trace_dict = {
        "name": "agent",
        "input": "Book a table",
        "output": "Table booked",
        "children": [],
    }
    if mode == "async":
        asyncio.run(metric.a_measure(test_case, _show_indicator=False))
    else:
        metric.measure(test_case, _show_indicator=False)


def check_result(
    metric_class, mode, raw_json, include_reason, empty_plan=False, strict=False
):
    judge = AgenticJudge(raw_json, empty_plan)
    metric = metric_class(
        model=judge,
        eval_mode="llm",
        async_mode=mode != "sync",
        include_reason=include_reason,
        strict_mode=strict,
    )

    run_metric(metric, mode)

    expected_score = 1 if empty_plan else 0 if strict else 0.8
    assert metric.score == expected_score
    assert metric.success is (expected_score >= metric.threshold)
    if include_reason:
        if empty_plan:
            assert "no plans" in metric.reason
        else:
            assert metric.reason == "Judge explanation"
    else:
        assert metric.reason is None
    expected_calls = 2 if empty_plan or metric_class in METRICS[:2] else 3
    assert (judge.sync_calls, judge.async_calls) == (
        (expected_calls, 0) if mode == "sync" else (0, expected_calls)
    )


@pytest.mark.parametrize("metric_class", METRICS)
@pytest.mark.parametrize("mode", ["sync", "async-wrapper", "async"])
@pytest.mark.parametrize("raw_json", [True, False], ids=["json", "schema"])
@pytest.mark.parametrize("include_reason", [False, True])
def test_agentic_metrics_honor_include_reason(
    metric_class, mode, raw_json, include_reason
):
    check_result(metric_class, mode, raw_json, include_reason)


@pytest.mark.parametrize(
    "metric_class", [PlanQualityMetric, PlanAdherenceMetric]
)
@pytest.mark.parametrize("mode", ["sync", "async-wrapper", "async"])
@pytest.mark.parametrize("raw_json", [True, False], ids=["json", "schema"])
@pytest.mark.parametrize("include_reason", [False, True])
def test_empty_plan_honors_include_reason(
    metric_class, mode, raw_json, include_reason
):
    check_result(metric_class, mode, raw_json, include_reason, empty_plan=True)


@pytest.mark.parametrize("metric_class", METRICS)
@pytest.mark.parametrize("mode", ["sync", "async-wrapper", "async"])
def test_reason_suppression_preserves_strict_scoring(metric_class, mode):
    check_result(metric_class, mode, False, False, strict=True)
