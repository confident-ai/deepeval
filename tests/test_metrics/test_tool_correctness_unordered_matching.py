"""Deterministic matching regressions; no evaluation-model calls."""

from itertools import permutations
from unittest.mock import patch

import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from tests.test_core.stubs import DummyModel


def measure(called, expected, **kwargs):
    with patch(
        "deepeval.metrics.tool_correctness.tool_correctness.initialize_model",
        return_value=(DummyModel(), True),
    ):
        metric = ToolCorrectnessMetric(
            eval_mode="llm",
            async_mode=False,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
            **kwargs,
        )
    metric.measure(
        LLMTestCase(
            input="Search twice.",
            actual_output="Done.",
            tools_called=list(called),
            expected_tools=list(expected),
        ),
        _show_indicator=False,
    )
    return metric


def test_unordered_repeated_tool_wildcard_is_permutation_invariant():
    wildcard = ToolCall(name="search")
    constrained = ToolCall(name="search", input_parameters={"city": "NYC"})
    other = ToolCall(name="search", input_parameters={"city": "LAX"})
    for expected in permutations([wildcard, constrained]):
        for called in permutations([constrained, other]):
            metric = measure(called, expected)
            assert metric.score == 1
            assert "All expected tools" in metric.reason


def test_unordered_maximizes_partial_credit_not_just_number_of_matches():
    first = ToolCall(name="search", input_parameters={"a": 1, "b": 2})
    second = ToolCall(name="search", input_parameters={"a": 1, "b": 9})
    other = ToolCall(name="search", input_parameters={"a": 3, "b": 2})
    # Both matches to second have .5 or 0 except its identical call (1).
    # Pair first with other (.5), second with its identical call (1).
    for expected in permutations([first, second]):
        for called in permutations([other, second]):
            metric = measure(called, expected)
            assert metric.score == pytest.approx(0.75)


def test_unordered_never_reuses_one_call():
    metric = measure([ToolCall(name="search")], [ToolCall(name="search")] * 2)
    assert metric.score == 0.5
    assert "missing tools" in metric.reason


def test_ordered_matching_is_not_replaced():
    wildcard = ToolCall(name="search")
    constrained = ToolCall(name="search", input_parameters={"city": "NYC"})
    other = ToolCall(name="search", input_parameters={"city": "LAX"})
    assert (
        measure(
            [constrained, other],
            [wildcard, constrained],
            should_consider_ordering=True,
        ).score
        == 0.5
    )


def test_assignment_matches_exhaustive_rectangular_reference():
    from itertools import product

    from deepeval.metrics.tool_correctness.tool_correctness import (
        _maximum_weight_assignment,
    )

    for rows in range(1, 4):
        for columns in range(1, 4):
            for flat in product((0.0, 0.5, 1.0), repeat=rows * columns):
                weights = [
                    flat[i * columns : (i + 1) * columns] for i in range(rows)
                ]
                pairs = _maximum_weight_assignment(weights)
                assert len({i for i, _ in pairs}) == len(pairs)
                assert len({j for _, j in pairs}) == len(pairs)
                assert len(pairs) == min(rows, columns)
                actual = sum(weights[i][j] for i, j in pairs)
                if rows <= columns:
                    reference = max(
                        sum(weights[i][j] for i, j in enumerate(indices))
                        for indices in permutations(range(columns), rows)
                    )
                else:
                    reference = max(
                        sum(weights[i][j] for j, i in enumerate(indices))
                        for indices in permutations(range(rows), columns)
                    )
                assert actual == reference
