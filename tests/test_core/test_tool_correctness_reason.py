from unittest.mock import Mock

import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import (
    LLMTestCase,
    ToolCall,
    ToolCallParams,
    ToolCallType,
)


def _measure(expected, called, **kwargs):
    model = Mock(spec=DeepEvalBaseLLM)
    model.get_model_name.return_value = "offline"
    metric = ToolCorrectnessMetric(model=model, async_mode=False, **kwargs)
    metric.measure(
        LLMTestCase(
            input="Search and summarize.",
            actual_output="Here are the results.",
            expected_tools=expected,
            tools_called=called,
        ),
        _show_indicator=False,
    )
    return metric


@pytest.mark.parametrize("ordered", [False, True])
def test_matched_types_do_not_explain_a_missing_tool(ordered):
    searches = [
        ToolCall(name="search"),
        ToolCall(name="search", type=ToolCallType.MCP),
    ]
    metric = _measure(
        searches + [ToolCall(name="summarize")],
        searches,
        should_consider_ordering=ordered,
    )

    assert metric.score == 2 / 3
    assert "missing tools ['summarize']" in metric.reason
    assert "tool type mismatches" not in metric.reason


def test_missing_occurrence_does_not_reuse_a_matching_call():
    search = ToolCall(name="search")
    metric = _measure(
        [search, ToolCall(name="search", type=ToolCallType.MCP)], [search]
    )

    assert metric.score == 0.5
    assert "missing tools ['search']" in metric.reason
    assert "tool type mismatches" not in metric.reason


def test_each_wrong_type_call_explains_only_one_mismatch():
    metric = _measure(
        [ToolCall(name="search"), ToolCall(name="search")],
        [ToolCall(name="search", type=ToolCallType.MCP)],
    )

    assert metric.score == 0
    assert "missing tools ['search']" in metric.reason
    assert metric.reason.count("search (expected FUNCTION, called MCP)") == 1


@pytest.mark.parametrize(
    "params, fields",
    [
        ([], {}),
        ([ToolCallParams.INPUT_PARAMETERS, ToolCallParams.OUTPUT], {}),
        ([ToolCallParams.INPUT_PARAMETERS], {"output": "x"}),
        ([ToolCallParams.OUTPUT], {"input_parameters": {"q": 1}}),
    ],
)
def test_swapped_types_are_an_ordering_issue(params, fields):
    search = ToolCall(name="search", **fields)
    mcp_search = ToolCall(name="search", type=ToolCallType.MCP, **fields)
    metric = _measure(
        [search, mcp_search],
        [mcp_search, search],
        should_consider_ordering=True,
        evaluation_params=params,
    )

    assert metric.score == 0.5
    assert "out-of-order tools ['search']" in metric.reason
    assert "tool type mismatches" not in metric.reason
