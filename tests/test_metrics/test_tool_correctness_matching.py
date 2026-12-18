import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from tests.test_metrics.system_one_fakes import CannedLLM


def test_repeated_tool_calls_are_paired_for_the_best_total_score():
    # The first expected call matches the first actual call best (2 of 3
    # parameters), but that call is the exact match for the second expected
    # call. Pairing in order scores (2/3 + 1/3) / 2 = 0.5, while pairing
    # the first expected call with the second actual call scores
    # (1/2 + 1) / 2 = 0.75 for the same calls.
    metric = ToolCorrectnessMetric(
        model=CannedLLM(),
        async_mode=False,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
    )
    test_case = LLMTestCase(
        input="Search twice",
        actual_output="search() search()",
        tools_called=[
            ToolCall(
                name="search",
                input_parameters={"x": 1, "y": 2, "z": 3},
            ),
            ToolCall(name="search", input_parameters={"x": 1}),
        ],
        expected_tools=[
            ToolCall(name="search", input_parameters={"x": 1, "y": 2}),
            ToolCall(
                name="search",
                input_parameters={"x": 1, "y": 2, "z": 3},
            ),
        ],
    )

    assert metric.measure(test_case, _show_indicator=False) == pytest.approx(
        0.75
    )
    assert "different input parameters for ['search']" in metric.reason
