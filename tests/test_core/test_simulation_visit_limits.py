import pytest

from deepeval.simulator.simulation_graph.node import SimulationNode


@pytest.mark.parametrize(
    "limit", [True, False, 1.5, float("nan"), float("inf"), "3", 0, -1]
)
def test_simulation_visit_limit_requires_a_positive_integer(limit):
    with pytest.raises(ValueError, match="positive integer"):
        SimulationNode(lambda: "Next question", max_visits=limit)


def test_simulation_visit_limit_allows_an_integer_or_no_limit():
    assert SimulationNode(lambda: "Next question", max_visits=3).max_visits == 3
    assert SimulationNode(lambda: "Next question").max_visits is None
