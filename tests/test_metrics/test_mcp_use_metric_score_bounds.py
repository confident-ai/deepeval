import json

import pytest
from pydantic import ValidationError

from deepeval.metrics import MCPUseMetric
from deepeval.test_case import LLMTestCase, MCPServer, ToolCall
from tests.test_metrics.system_one_fakes import ScriptedLLM


@pytest.fixture
def mcp_test_case():
    return LLMTestCase(
        input="Look up the weather in Paris.",
        actual_output="It is 14 C in Paris.",
        mcp_servers=[
            MCPServer(
                server_name="search",
                available_tools=[
                    {"name": "web_search", "description": "Search the web"}
                ],
            )
        ],
        tools_called=[
            ToolCall(name="web_search", input_parameters={"city": "Paris"})
        ],
    )


def _metric(primitive_score, argument_score, async_mode):
    judge = ScriptedLLM(
        [
            json.dumps({"score": score, "reason": "Scripted verdict."})
            for score in (primitive_score, argument_score)
        ]
    )
    return MCPUseMetric(
        model=judge,
        eval_mode="llm",
        async_mode=async_mode,
        include_reason=False,
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "primitive_score, argument_score",
    [
        (1.5, 0.9),
        (0.9, 1.5),
        (-0.25, 0.9),
        (0.9, -0.25),
        (float("nan"), 0.9),
    ],
)
def test_invalid_judge_scores_are_rejected(
    mcp_test_case, primitive_score, argument_score, async_mode
):
    metric = _metric(primitive_score, argument_score, async_mode)

    with pytest.raises(ValidationError, match="between 0 and 1"):
        metric.measure(mcp_test_case, _show_indicator=False)


@pytest.mark.parametrize(
    "primitive_score, argument_score, expected_score",
    [(0.0, 1.0, 0.0), (0.9, 0.8, 0.8), (1.0, 1.0, 1.0)],
)
def test_valid_judge_scores_are_preserved(
    mcp_test_case, primitive_score, argument_score, expected_score
):
    metric = _metric(primitive_score, argument_score, async_mode=False)

    assert (
        metric.measure(mcp_test_case, _show_indicator=False) == expected_score
    )
