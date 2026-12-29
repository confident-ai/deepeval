import pytest

from deepeval.dataset import ConversationalGolden
from deepeval.dataset.utils import convert_convo_goldens_to_convo_test_cases
from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import ConversationToolCorrectnessMetric
from deepeval.test_case import (
    ConversationalTestCase,
    ToolCall,
    ToolCallParams,
    ToolCallType,
    Turn,
)


def _search(destination):
    return ToolCall(
        name="search_flights", input_parameters={"destination": destination}
    )


def _book():
    return ToolCall(name="book_flight", input_parameters={})


def _conversation(*tools_per_assistant_turn, expected_tools=None):
    turns = []
    for tools_called in tools_per_assistant_turn:
        turns.append(Turn(role="user", content="hi"))
        turns.append(
            Turn(role="assistant", content="ok", tools_called=tools_called)
        )
    return ConversationalTestCase(turns=turns, expected_tools=expected_tools)


def test_collects_tools_across_all_assistant_turns():
    metric = ConversationToolCorrectnessMetric()
    score = metric.measure(
        _conversation(
            [_search("123")],
            None,
            [_book()],
            expected_tools=[_search("123"), _book()],
        ),
        _show_indicator=False,
    )
    assert score == 1
    assert [t.name for t in metric.tools_called] == [
        "search_flights",
        "book_flight",
    ]
    assert metric.success is True


def test_missing_expected_tool_lowers_the_score():
    metric = ConversationToolCorrectnessMetric()
    score = metric.measure(
        _conversation(
            [_search("123")], [], expected_tools=[_search("123"), _book()]
        ),
        _show_indicator=False,
    )
    assert score == 0.5
    assert "book_flight" in metric.reason


def test_user_turn_tools_are_ignored():
    test_case = _conversation([], expected_tools=[_book()])
    test_case.turns[0] = Turn(role="user", content="hi", tools_called=[_book()])
    metric = ConversationToolCorrectnessMetric()
    assert metric.measure(test_case, _show_indicator=False) == 0


def test_empty_expected_tools_means_no_calls_expected():
    metric = ConversationToolCorrectnessMetric()
    assert (
        metric.measure(
            _conversation([], [], expected_tools=[]), _show_indicator=False
        )
        == 1
    )
    assert (
        metric.measure(
            _conversation([_book()], expected_tools=[]),
            _show_indicator=False,
        )
        == 0
    )


def test_ordering_is_across_the_conversation():
    expected = [_search("123"), _book()]
    in_order = _conversation(
        [_search("123")], [_book()], expected_tools=expected
    )
    reversed_order = _conversation(
        [_book()], [_search("123")], expected_tools=expected
    )
    metric = ConversationToolCorrectnessMetric(should_consider_ordering=True)
    assert metric.measure(in_order, _show_indicator=False) == 1
    assert metric.measure(reversed_order, _show_indicator=False) < 1


def test_exact_match_rejects_extra_calls():
    metric = ConversationToolCorrectnessMetric(should_exact_match=True)
    score = metric.measure(
        _conversation(
            [_search("123")], [_search("123")], expected_tools=[_search("123")]
        ),
        _show_indicator=False,
    )
    assert score == 0


def test_input_parameters_are_compared_when_asked():
    case = _conversation([_search("999")], expected_tools=[_search("123")])
    assert (
        ConversationToolCorrectnessMetric().measure(case, _show_indicator=False)
        == 1
    )
    assert (
        ConversationToolCorrectnessMetric(
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
        ).measure(case, _show_indicator=False)
        == 0
    )


def test_strict_mode_zeroes_a_partial_score():
    metric = ConversationToolCorrectnessMetric(strict_mode=True)
    score = metric.measure(
        _conversation(
            [_search("123")], expected_tools=[_search("123"), _book()]
        ),
        _show_indicator=False,
    )
    assert score == 0
    assert metric.success is False


def test_errors_without_expected_tools():
    metric = ConversationToolCorrectnessMetric()
    with pytest.raises(MissingTestCaseParamsError, match="expected_tools"):
        metric.measure(_conversation([_search("123")]), _show_indicator=False)


def test_golden_expected_tools_reach_the_test_case():
    golden = ConversationalGolden(
        scenario="User wants to book a flight.",
        turns=[Turn(role="user", content="Book me a flight to Tokyo.")],
        expected_tools=[{"name": "book_flight"}],
    )
    assert (
        golden.model_dump(by_alias=True)["expectedTools"][0]["name"]
        == "book_flight"
    )
    (test_case,) = convert_convo_goldens_to_convo_test_cases([golden])
    assert [t.name for t in test_case.expected_tools] == ["book_flight"]


def test_expected_tools_round_trips_through_aliases_and_api():
    from deepeval.test_case.api import create_api_test_case

    test_case = ConversationalTestCase.model_validate(
        {
            "turns": [{"role": "user", "content": "hi"}],
            "expectedTools": [{"name": "search_flights"}],
        }
    )
    assert test_case.expected_tools[0].name == "search_flights"
    api = create_api_test_case(test_case, index=0).model_dump(by_alias=True)
    assert api["expectedTools"][0]["name"] == "search_flights"


async def test_a_measure_matches_measure():
    case = _conversation([_search("1")], expected_tools=[_search("1")])
    assert (
        await ConversationToolCorrectnessMetric().a_measure(
            case, _show_indicator=False
        )
        == 1
    )


def _pinned(tool, turn):
    return tool.model_copy(update={"turn": turn})


def test_pinned_tool_must_be_called_on_its_turn():
    on_time = _conversation(
        [_search("1")], [_book()], expected_tools=[_pinned(_book(), 3)]
    )
    too_early = _conversation(
        [_book()], [], expected_tools=[_pinned(_book(), 3)]
    )
    metric = ConversationToolCorrectnessMetric()
    assert metric.measure(on_time, _show_indicator=False) == 1
    assert metric.measure(too_early, _show_indicator=False) == 0
    assert "book_flight" in metric.reason


def test_pinned_and_unpinned_tools_are_scored_separately():
    metric = ConversationToolCorrectnessMetric()
    score = metric.measure(
        _conversation(
            [_search("1")],
            [],
            expected_tools=[_search("1"), _pinned(_book(), 3)],
        ),
        _show_indicator=False,
    )
    assert score == 0.5
    assert [c["check"] for c in metric.check_scores] == [
        "Turn 3",
        "Any turn",
    ]
    assert "Turn 3 (0.00)" in metric.reason


def test_a_pinned_call_is_not_counted_again_for_any_turn():
    metric = ConversationToolCorrectnessMetric(should_exact_match=True)
    score = metric.measure(
        _conversation(
            [_search("1")],
            [_book()],
            expected_tools=[_search("1"), _pinned(_book(), 3)],
        ),
        _show_indicator=False,
    )
    assert score == 1


def test_turn_must_point_at_an_assistant_turn():
    metric = ConversationToolCorrectnessMetric()
    with pytest.raises(
        MissingTestCaseParamsError, match="not an assistant turn"
    ):
        metric.measure(
            _conversation([_book()], expected_tools=[_pinned(_book(), 0)]),
            _show_indicator=False,
        )
    with pytest.raises(MissingTestCaseParamsError, match="only has 2 turns"):
        metric.measure(
            _conversation([_book()], expected_tools=[_pinned(_book(), 5)]),
            _show_indicator=False,
        )


def test_turn_does_not_change_tool_equality_or_unset_payloads():
    assert _pinned(_book(), 3) == _book()
    assert "turn" not in _book().model_dump(by_alias=True, exclude_none=True)
    assert (
        _pinned(_book(), 3).model_dump(by_alias=True, exclude_none=True)["turn"]
        == 3
    )


def test_unpinned_tool_can_be_called_on_a_pinned_turn():
    metric = ConversationToolCorrectnessMetric()
    score = metric.measure(
        _conversation(
            [_search("1"), _book()],
            [],
            expected_tools=[_search("1"), _pinned(_book(), 1)],
        ),
        _show_indicator=False,
    )
    assert score == 1


def test_one_call_cannot_meet_a_pinned_and_an_unpinned_tool():
    metric = ConversationToolCorrectnessMetric()
    score = metric.measure(
        _conversation(
            [_book()],
            expected_tools=[_book(), _pinned(_book(), 1)],
        ),
        _show_indicator=False,
    )
    assert score == 0.5


def test_pinned_tool_uses_the_call_that_matches_its_input_parameters():
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        should_exact_match=True,
    )
    score = metric.measure(
        _conversation(
            [_search("LAX"), _search("NYC")],
            expected_tools=[_search("LAX"), _pinned(_search("NYC"), 1)],
        ),
        _show_indicator=False,
    )
    assert score == 0.5
    assert [c["score"] for c in metric.check_scores] == [0, 1]


def test_pinned_call_removal_is_by_position_not_by_equality():
    # `ToolCall.__eq__` ignores `type`, so a FUNCTION call and an MCP call
    # with the same name and payload compare equal even though
    # `_ToolCallScorer` requires the types to match. Only the MCP call
    # satisfies the pinned expectation, so removing it by value would leave
    # the MCP call in the "Any turn" pool and fail the unpinned FUNCTION
    # expectation that the FUNCTION call actually met.
    function_call = ToolCall(name="lookup", type=ToolCallType.FUNCTION)
    mcp_call = ToolCall(name="lookup", type=ToolCallType.MCP)
    metric = ConversationToolCorrectnessMetric()
    score = metric.measure(
        _conversation(
            [function_call, mcp_call],
            expected_tools=[
                ToolCall(name="lookup", type=ToolCallType.MCP, turn=1),
                ToolCall(name="lookup", type=ToolCallType.FUNCTION),
            ],
        ),
        _show_indicator=False,
    )
    assert score == 1
    assert [c["score"] for c in metric.check_scores] == [1, 1]


@pytest.mark.parametrize(
    "calls",
    [[_search("LAX"), _search("NYC")], [_search("NYC"), _search("LAX")]],
)
def test_pinned_tool_leaves_the_call_unpinned_tools_need(calls):
    # Either call meets the pinned tool, but only search(LAX) meets the
    # unpinned one, so the score must not depend on the call order.
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    )
    score = metric.measure(
        _conversation(
            calls,
            expected_tools=[
                _pinned(ToolCall(name="search_flights"), 1),
                _search("LAX"),
            ],
        ),
        _show_indicator=False,
    )
    assert score == 1
    assert [c["score"] for c in metric.check_scores] == [1, 1]


def test_ordered_pinned_check_keeps_the_call_its_order_needs():
    # In order, the pinned search must come before the pinned book, so it
    # can only be search(LAX), which leaves nothing for the unpinned tool.
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        should_consider_ordering=True,
    )
    score = metric.measure(
        _conversation(
            [_search("LAX"), _book(), _search("NYC")],
            expected_tools=[
                _pinned(ToolCall(name="search_flights"), 1),
                _pinned(_book(), 1),
                _search("LAX"),
            ],
        ),
        _show_indicator=False,
    )
    assert score == 0.5
    assert [c["score"] for c in metric.check_scores] == [1, 0]


def test_pinned_tool_leaves_the_pool_that_scores_best_across_turns():
    # search(NYC) is the only call that partly meets the unpinned
    # search(NYC, passengers=1); another turn already has a search(LAX), so
    # the pinned tool must take the first search(LAX), not search(NYC).
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    )
    score = metric.measure(
        _conversation(
            [_search("LAX"), _search("NYC")],
            [_search("LAX")],
            expected_tools=[
                _pinned(ToolCall(name="search_flights"), 1),
                _search("LAX"),
                ToolCall(
                    name="search_flights",
                    input_parameters={"destination": "NYC", "passengers": 1},
                ),
            ],
        ),
        _show_indicator=False,
    )
    assert score == 0.875
    assert [c["score"] for c in metric.check_scores] == [1, 0.75]


@pytest.mark.parametrize(
    "calls",
    [[_search("LAX"), _search("NYC")], [_search("NYC"), _search("LAX")]],
)
def test_pinned_tools_in_different_turns_hold_back_calls_together(calls):
    # Turn 3 has only search(LAX), so its pinned tool takes it. Turn 1 must
    # then keep its own search(LAX) for the unpinned one; judged alone, it
    # would keep search(NYC), counting on the search(LAX) turn 3 takes.
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    )
    score = metric.measure(
        _conversation(
            calls,
            [_search("LAX")],
            expected_tools=[
                _pinned(ToolCall(name="search_flights"), 1),
                _pinned(ToolCall(name="search_flights"), 3),
                _search("LAX"),
                ToolCall(
                    name="search_flights",
                    input_parameters={"destination": "NYC", "passengers": 1},
                ),
            ],
        ),
        _show_indicator=False,
    )
    assert score == pytest.approx(5 / 6)
    assert [c["score"] for c in metric.check_scores] == [1, 1, 0.5]


@pytest.mark.parametrize("first", [("x", "y"), ("y", "x")])
def test_several_pinned_tools_move_their_hold_backs_at_once(first):
    pins = [_pinned(ToolCall(name="search_flights"), i) for i in (1, 3, 5)]
    test_case = _conversation(
        [_search(d) for d in first],
        [_search("x"), _search("z")],
        [_search("y"), _search("w")],
        expected_tools=pins + [_search(d) for d in "xyz"],
    )
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    )
    assert metric.measure(test_case, _show_indicator=False) == 1


def test_a_call_a_pinned_tool_needs_is_not_left_for_any_turn():
    # Three expected tools, two calls: the pinned search("x") needs the only
    # search("x"), so nothing is left for the unpinned one.
    metric = ConversationToolCorrectnessMetric(
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    )
    score = metric.measure(
        _conversation(
            [_search("x"), _search("y")],
            expected_tools=[
                _pinned(ToolCall(name="search_flights"), 1),
                _pinned(_search("x"), 1),
                _search("x"),
            ],
        ),
        _show_indicator=False,
    )
    assert score == 0.5
    assert [c["score"] for c in metric.check_scores] == [1, 0]
