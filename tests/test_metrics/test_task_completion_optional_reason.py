import asyncio
import json
from typing import Any

import pytest

from deepeval.metrics import TaskCompletionMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


class OptionalReasonJudge(DeepEvalBaseLLM):
    def __init__(self, raw_json, reason_fields):
        self.raw_json = raw_json
        self.reason_fields = reason_fields
        self.sync_calls = 0
        self.async_calls = 0
        super().__init__("optional-reason-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "optional-reason-judge"

    def reply(self, schema):
        if schema.__name__ == "TaskAndOutcome":
            data = {"task": "Book a table", "outcome": "Table booked"}
        else:
            data = {"verdict": 0.8, **self.reason_fields}
        return json.dumps(data) if self.raw_json else schema(**data)

    def generate(self, prompt, schema) -> Any:
        self.sync_calls += 1
        return self.reply(schema)

    async def a_generate(self, prompt, schema) -> Any:
        self.async_calls += 1
        return self.reply(schema)


@pytest.mark.parametrize("mode", ["sync", "async-wrapper", "async"])
@pytest.mark.parametrize("raw_json", [True, False], ids=["json", "schema"])
@pytest.mark.parametrize(
    "reason_fields,expected_reason",
    [({}, None), ({"reason": None}, None), ({"reason": "Booked"}, "Booked")],
    ids=["omitted", "null", "provided"],
)
def test_task_completion_accepts_optional_reason(
    mode, raw_json, reason_fields, expected_reason
):
    judge = OptionalReasonJudge(raw_json, reason_fields)
    metric = TaskCompletionMetric(
        model=judge, eval_mode="llm", async_mode=mode != "sync"
    )
    test_case = LLMTestCase(input="Book a table", actual_output="Table booked")

    if mode == "async":
        score = asyncio.run(metric.a_measure(test_case, _show_indicator=False))
    else:
        score = metric.measure(test_case, _show_indicator=False)

    assert score == 0.8
    assert metric.reason == expected_reason
    assert metric.success is True
    assert metric.task == "Book a table"
    assert metric.outcome == "Table booked"
    assert (judge.sync_calls, judge.async_calls) == (
        (2, 0) if mode == "sync" else (0, 2)
    )
