"""Regression test for AgentLoopDetectionMetric cycle detection.

Suggested upstream location: append to tests/test_agent_loop_detection.py
(it uses that module's _make_tool_span / _make_test_case helpers).

Bug: _input_hash returned str(raw)[:64] instead of hashing, so nested
same-name agents whose inputs share a 64-character prefix (shared context
or instructions before the differing subtask) received identical DFS
labels and were scored as a recursive cycle.
"""

from deepeval.metrics.agent_loop_detection import AgentLoopDetectionMetric


def test_same_name_long_common_prefix_input_not_a_cycle():
    prefix = (
        "Context: Paris trip, 2 guests, budget EUR 2000, dates in June. "
        "Shared instructions for every subtask follow here. Task: "
    )
    assert len(prefix) > 64

    inner_planner = {
        "type": "agent",
        "name": "planner",
        "input": prefix + "cancel the hotel",
        "output": "hotel cancelled",
        "children": [],
    }
    outer_planner = {
        "type": "agent",
        "name": "planner",
        "input": prefix + "book a hotel",
        "output": "hotel booked",
        "children": [
            _make_tool_span(  # noqa: F821 - helper from upstream test module
                "delegate", {"to": "planner"}, children=[inner_planner]
            ),
        ],
    }
    metric = AgentLoopDetectionMetric(
        check_tool_repetition=False,
        check_reasoning_stagnation=False,
        check_call_graph_cycles=True,
    )
    tc = _make_test_case(outer_planner)  # noqa: F821 - upstream helper
    metric._calculate_metric(tc)

    # Different inputs after a long shared prefix are not a cycle.
    assert metric.score_breakdown["call_graph_cycles"] == 1.0
    assert metric.success is True
