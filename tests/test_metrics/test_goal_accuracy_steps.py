"""Offline regression tests for GoalAccuracyMetric step extraction.

Guards against quadratic duplication of earlier assistant turns and repeated
"Assistant messages:" headers in GoalAccuracyMetric._goal_and_steps_taken().
"""

import asyncio

import pytest

from deepeval.metrics import GoalAccuracyMetric
from deepeval.metrics.utils import get_unit_interactions
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, ToolCall, Turn


class RecordingJudge(DeepEvalBaseLLM):
    """Offline stub judge that records every prompt it receives."""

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
        return self.generate(prompt, schema=schema, **kwargs)


@pytest.mark.parametrize("async_mode", [False, True])
def test_each_assistant_turn_appears_once_in_prompts(async_mode):
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        async_mode=async_mode,
        include_reason=False,
    )
    markers = [f"STEP-{i}" for i in range(5)]
    turns = [
        Turn(role="user", content="Book me a flight to Paris and a hotel."),
        *[
            Turn(role="assistant", content=f"{marker}: completed action")
            for marker in markers
        ],
    ]

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)

    # First two prompts are goal accuracy and plan evaluation.
    assert len(judge.prompts) >= 2
    for prompt in judge.prompts[:2]:
        assert {m: prompt.count(m) for m in markers} == {m: 1 for m in markers}
        assert prompt.count("Assistant messages:") == 1


def test_a_measure_sends_each_assistant_turn_once():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        include_reason=False,
    )
    markers = ["STEP-A", "STEP-B", "STEP-C", "STEP-D", "STEP-E"]
    turns = [
        Turn(role="user", content="Plan my weekend trip."),
        *[
            Turn(role="assistant", content=f"{marker}: done")
            for marker in markers
        ],
    ]

    asyncio.run(
        metric.a_measure(
            ConversationalTestCase(turns=turns), _show_indicator=False
        )
    )

    assert len(judge.prompts) >= 2
    for prompt in judge.prompts[:2]:
        assert {m: prompt.count(m) for m in markers} == {m: 1 for m in markers}
        assert prompt.count("Assistant messages:") == 1


def test_goal_and_steps_taken_linear_and_isolated():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(model=judge, eval_mode="llm", async_mode=False)
    n = 10
    markers = [f"TURN-{i:02d}" for i in range(n)]
    turns = [
        Turn(role="user", content="Run the 10-step checklist."),
        *[
            Turn(role="assistant", content=f"{marker}: checked")
            for marker in markers
        ],
    ]

    (goal,) = metric._goal_and_steps_taken(get_unit_interactions(turns))

    assert len(goal.steps_taken) == n
    for i, step in enumerate(goal.steps_taken):
        assert markers[i] in step
        assert "Assistant messages:" not in step
        for j, other in enumerate(markers):
            if j != i:
                assert other not in step

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)
    for prompt in judge.prompts[:2]:
        assert {m: prompt.count(m) for m in markers} == {m: 1 for m in markers}
        assert prompt.count("Assistant messages:") == 1


def test_tools_called_not_duplicated_across_turns():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        async_mode=False,
        include_reason=False,
    )
    turns = [
        Turn(role="user", content="Book flight and hotel."),
        Turn(
            role="assistant",
            content="STEP-1: searching flights",
            tools_called=[ToolCall(name="search_flights")],
        ),
        Turn(
            role="assistant",
            content="STEP-2: booking hotel",
            tools_called=[ToolCall(name="book_hotel")],
        ),
        Turn(role="assistant", content="STEP-3: all confirmed"),
    ]

    (goal,) = metric._goal_and_steps_taken(get_unit_interactions(turns))
    assert len(goal.steps_taken) == 3
    assert "search_flights" in goal.steps_taken[0]
    assert "search_flights" not in goal.steps_taken[1]
    assert "search_flights" not in goal.steps_taken[2]
    assert "book_hotel" in goal.steps_taken[1]
    assert "book_hotel" not in goal.steps_taken[2]

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)
    for prompt in judge.prompts[:2]:
        assert prompt.count("STEP-1") == 1
        assert prompt.count("STEP-2") == 1
        assert prompt.count("STEP-3") == 1
        assert prompt.count("search_flights") == 1
        assert prompt.count("book_hotel") == 1
        assert prompt.count("Tools called:") == 2
        assert prompt.count("Assistant messages:") == 1


def test_single_turn_preserves_prompt_format():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        async_mode=False,
        include_reason=False,
    )
    turns = [
        Turn(role="user", content="Confirm my order status."),
        Turn(role="assistant", content="SINGLE-REPLY-OK: order shipped."),
    ]

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)

    for prompt in judge.prompts[:2]:
        assert (
            "Assistant messages: \nSINGLE-REPLY-OK: order shipped. \n" in prompt
        )
        assert prompt.count("Assistant messages:") == 1
        assert prompt.count("SINGLE-REPLY-OK: order shipped.") == 1


def test_user_only_unit_and_empty_assistant_turn():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        async_mode=False,
        include_reason=False,
    )

    user_only = [Turn(role="user", content="Hello?")]
    (empty_goal,) = metric._goal_and_steps_taken([user_only])
    assert empty_goal.steps_taken == []
    assert metric._format_steps_taken(empty_goal.steps_taken) == ""

    turns = [
        Turn(role="user", content="Check status."),
        Turn(role="assistant", content=""),
        Turn(role="assistant", content="FINAL-STATUS: green"),
    ]
    (goal,) = metric._goal_and_steps_taken(get_unit_interactions(turns))
    assert len(goal.steps_taken) == 2

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)
    for prompt in judge.prompts[:2]:
        assert prompt.count("FINAL-STATUS: green") == 1
        assert prompt.count("Assistant messages:") == 1


def test_multiple_unit_interactions_isolated():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        async_mode=False,
        include_reason=False,
    )
    turns = [
        Turn(role="user", content="TASK-1"),
        Turn(role="assistant", content="U1-STEP-1"),
        Turn(role="assistant", content="U1-STEP-2"),
        Turn(role="user", content="TASK-2"),
        Turn(role="assistant", content="U2-STEP-1"),
        Turn(role="assistant", content="U2-STEP-2"),
    ]

    goals = metric._goal_and_steps_taken(get_unit_interactions(turns))
    assert len(goals) == 2
    assert len(goals[0].steps_taken) == 2
    assert len(goals[1].steps_taken) == 2

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)

    # 2 goal prompts + 2 plan prompts
    assert len(judge.prompts) >= 4
    goal_p1, goal_p2, plan_p1, plan_p2 = judge.prompts[:4]
    for p in (goal_p1, plan_p1):
        assert p.count("U1-STEP-1") == 1
        assert p.count("U1-STEP-2") == 1
        assert "U2-STEP-1" not in p
        assert p.count("Assistant messages:") == 1
    for p in (goal_p2, plan_p2):
        assert p.count("U2-STEP-1") == 1
        assert p.count("U2-STEP-2") == 1
        assert "U1-STEP-1" not in p
        assert p.count("Assistant messages:") == 1


def test_assistant_first_with_multiple_replies():
    judge = RecordingJudge()
    metric = GoalAccuracyMetric(
        model=judge,
        eval_mode="llm",
        async_mode=False,
        include_reason=False,
    )
    turns = [
        Turn(role="assistant", content="GREETING: Hi!"),
        Turn(role="user", content="Book flight and hotel."),
        Turn(role="assistant", content="REPLY-1: searched"),
        Turn(role="assistant", content="REPLY-2: booked flight"),
        Turn(role="assistant", content="REPLY-3: booked hotel"),
    ]

    metric.measure(ConversationalTestCase(turns=turns), _show_indicator=False)

    for prompt in judge.prompts[:2]:
        assert "GREETING" not in prompt
        assert prompt.count("REPLY-1") == 1
        assert prompt.count("REPLY-2") == 1
        assert prompt.count("REPLY-3") == 1
        assert prompt.count("Assistant messages:") == 1
