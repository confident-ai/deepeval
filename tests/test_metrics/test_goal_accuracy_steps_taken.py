"""GoalAccuracyMetric must send each assistant turn to the judge exactly once.

Regression test for #3928. Uses a fake judge, so it needs no API key.
"""

import pytest

from deepeval.metrics import GoalAccuracyMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, ToolCall, Turn


class RecordingJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.prompts = []

    def load_model(self):
        return self

    def get_model_name(self):
        return "recording-judge"

    def generate(self, prompt, schema=None, **kwargs):
        self.prompts.append(prompt)
        return schema(score=1.0, reason="ok") if schema else "ok"

    async def a_generate(self, prompt, schema=None, **kwargs):
        return self.generate(prompt, schema)


def _test_case():
    return ConversationalTestCase(
        turns=[
            Turn(role="user", content="Book me a flight to Paris and a hotel."),
            Turn(role="assistant", content="STEP-A: searched flights"),
            Turn(
                role="assistant",
                content="STEP-B: booked the flight",
                tools_called=[ToolCall(name="book_flight_tool")],
            ),
            Turn(role="assistant", content="STEP-C: booked the hotel"),
        ]
    )


def _scoring_prompts(judge):
    # The goal and plan prompts are the ones that contain the steps.
    return [p for p in judge.prompts if "STEP-A" in p]


@pytest.mark.parametrize("async_mode", [False, True])
def test_each_assistant_turn_reaches_the_judge_once(async_mode):
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge, async_mode=async_mode, include_reason=False
    )
    metric.measure(_test_case())

    prompts = _scoring_prompts(judge)
    assert len(prompts) == 2  # goal prompt and plan prompt
    for prompt in prompts:
        for step in ("STEP-A", "STEP-B", "STEP-C"):
            assert prompt.count(step) == 1, step
        assert prompt.count("book_flight_tool") == 1


def test_steps_taken_has_one_entry_per_assistant_turn():
    metric = GoalAccuracyMetric(model=RecordingJudge())
    turns = _test_case().turns
    (goal_steps,) = metric._goal_and_steps_taken([turns])

    assert len(goal_steps.steps_taken) == 3
    assert goal_steps.steps_taken[0].startswith("STEP-A")
    assert goal_steps.steps_taken[2].startswith("STEP-C")
