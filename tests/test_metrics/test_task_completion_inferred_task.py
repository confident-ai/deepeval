"""TaskCompletionMetric must not carry a task it inferred from one test case
into the next.

`evaluate()` (and the optimizer and DAG nodes) give each test case a fresh
copy of the metric built by `copy_metrics`, which rebuilds the metric from its
attributes. When no `task` is given, `measure()` infers one from the test case;
if that inferred task is stored where the `task` argument lives, a copy made
after a measure treats it as user-given and judges every later test case
against the first one's task.
"""

import asyncio
import json
from typing import Optional

import pytest
from pydantic import BaseModel

from deepeval.metrics import TaskCompletionMetric
from deepeval.metrics.utils import copy_metrics
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


class _TaskEchoModel(DeepEvalBaseLLM):
    """Infers the task from the test case input and records the task each
    verdict prompt was asked to judge."""

    def __init__(self):
        self.judged_tasks = []

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return "task-echo"

    def generate(self, prompt: str, schema: Optional[BaseModel] = None):
        if '"task"' in prompt and '"outcome"' in prompt:
            user_input = prompt.split("Can you ")[-1].split("?")[0]
            return json.dumps({"task": user_input, "outcome": "done"})
        self.judged_tasks.append(prompt.split("Task:\n")[-1].split("\n")[0])
        return json.dumps({"verdict": 1, "reason": "ok"})

    async def a_generate(self, prompt: str, schema: Optional[BaseModel] = None):
        return self.generate(prompt, schema)


def _test_case(request: str) -> LLMTestCase:
    return LLMTestCase(
        input=f"Can you {request}?",
        actual_output="Done.",
        tools_called=[],
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_copied_metric_infers_task_from_its_own_test_case(async_mode):
    model = _TaskEchoModel()
    metric = TaskCompletionMetric(
        model=model, eval_mode="llm", async_mode=async_mode
    )
    metric.measure(_test_case("book a flight"), _show_indicator=False)

    copied = copy_metrics([metric])[0]
    copied.measure(_test_case("order a pizza"), _show_indicator=False)

    assert model.judged_tasks[-1] == "order a pizza"


def test_given_task_is_still_used_after_copy():
    model = _TaskEchoModel()
    metric = TaskCompletionMetric(
        task="water the plants", model=model, eval_mode="llm"
    )
    metric.measure(_test_case("book a flight"), _show_indicator=False)

    copied = copy_metrics([metric])[0]
    asyncio.run(
        copied.a_measure(_test_case("order a pizza"), _show_indicator=False)
    )

    assert model.judged_tasks == ["water the plants", "water the plants"]
