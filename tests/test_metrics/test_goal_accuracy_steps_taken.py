"""GoalAccuracyMetric must send each assistant turn to the judge exactly once.

Regression test for #3928. Uses a fake judge, so it needs no API key.
"""

import pytest

from deepeval.metrics import GoalAccuracyMetric
from deepeval.metrics.utils import print_tools_called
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


@pytest.mark.parametrize("async_mode", [False, True])
def test_steps_header_appears_once_per_prompt(async_mode):
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge, async_mode=async_mode, include_reason=False
    )
    metric.measure(_test_case())

    for prompt in _scoring_prompts(judge):
        assert prompt.count("Assistant messages:") == 1


def test_single_turn_prompt_is_unchanged_by_the_fix():
    """For one assistant turn there was nothing to repeat, so the judge must
    see exactly the prompt it saw before the fix, byte for byte."""
    tool = ToolCall(name="search_tool")
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge, async_mode=False, include_reason=False
    )
    metric.measure(
        ConversationalTestCase(
            turns=[
                Turn(role="user", content="Find flights to Paris."),
                Turn(
                    role="assistant",
                    content="STEP-A: searched flights",
                    tools_called=[tool],
                ),
            ]
        )
    )

    # How the steps were written before the fix (one assistant turn).
    before = (
        "Assistant messages: \n"
        "STEP-A: searched flights \n"
        f"Tools called: \n{print_tools_called([tool])} \n"
    )
    user_goal = "User messages: \nFind flights to Paris.\n"
    expected = {
        metric._get_prompt(
            method, task=user_goal, steps_taken=before, multimodal=False
        )
        for method in ("get_accuracy_score", "get_plan_evaluation_score")
    }
    assert set(_scoring_prompts(judge)) == expected


def test_separate_interactions_do_not_share_steps():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge, async_mode=False, include_reason=False
    )
    metric.measure(
        ConversationalTestCase(
            turns=[
                Turn(role="user", content="Book a flight."),
                Turn(role="assistant", content="STEP-A: booked the flight"),
                Turn(role="user", content="Now a hotel."),
                Turn(role="assistant", content="STEP-B: booked the hotel"),
            ]
        )
    )

    first = [p for p in judge.prompts if "STEP-A" in p]
    second = [p for p in judge.prompts if "STEP-B" in p]
    assert len(first) == 2 and len(second) == 2
    assert not any("STEP-B" in p for p in first)
    assert not any("STEP-A" in p for p in second)


def test_interaction_without_assistant_turn_has_no_steps():
    metric = GoalAccuracyMetric(model=RecordingJudge())
    turns = [Turn(role="user", content="Hello?")]
    (goal_steps,) = metric._goal_and_steps_taken([turns + turns])

    assert goal_steps.steps_taken == []
    assert metric._format_steps_taken(goal_steps.steps_taken) == ""
