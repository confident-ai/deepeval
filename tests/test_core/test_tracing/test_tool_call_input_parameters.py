"""A tool span's input becomes its call's ``input_parameters``, a dict."""

import pytest

from deepeval.test_case import ToolCall
from deepeval.tracing.tracing import tool_call_of
from deepeval.tracing.types import ToolSpan, TraceSpanStatus
from deepeval.tracing.utils import prepare_tool_call_input_parameters


def _tool_span(input):
    return ToolSpan(
        uuid="tool",
        status=TraceSpanStatus.SUCCESS,
        trace_uuid="trace",
        start_time=0.0,
        name="lookup",
        input=input,
        output="sunny",
    )


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"city": "Paris"}, {"city": "Paris"}),
        ({}, {}),
        (None, None),
        ("Paris", {"output": "Paris"}),
        ([1, 2], {"output": [1, 2]}),
        (5, {"output": 5}),
        # Falsy values are still the tool's input, not a dict to pass on.
        ("", {"output": ""}),
        (0, {"output": 0}),
        (0.0, {"output": 0.0}),
        (False, {"output": False}),
        ([], {"output": []}),
    ],
)
def test_input_parameters_are_a_dict(value, expected):
    assert prepare_tool_call_input_parameters(value) == expected


@pytest.mark.parametrize("value", ["", 0, False, [], ()])
def test_tool_call_of_a_span_with_a_falsy_input(value):
    call = tool_call_of(_tool_span(value))

    assert call == ToolCall(
        name="lookup",
        input_parameters={"output": [] if value == () else value},
        output="sunny",
    )
