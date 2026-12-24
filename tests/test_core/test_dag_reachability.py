import pytest

from deepeval.metrics.dag.graph import DeepAcyclicGraph
from deepeval.metrics.dag.utils import build_dag_from_payload


def _task(*children):
    return {
        "type": "TaskNode",
        "instructions": "Extract the answer.",
        "output_label": "answer",
        "children": list(children),
    }


@pytest.mark.parametrize(
    "load", [DeepAcyclicGraph.from_dict, build_dag_from_payload]
)
@pytest.mark.parametrize("multiturn", [False, True])
@pytest.mark.parametrize(
    "cycle", [{"a": _task("a")}, {"a": _task("b"), "b": _task("a")}]
)
def test_disconnected_cycle_is_not_silently_dropped(load, multiturn, cycle):
    payload = {"nodes": {"root": _task(), **cycle}}

    with pytest.raises(ValueError, match="unreachable.*'a'"):
        load(payload, multiturn=multiturn)


@pytest.mark.parametrize(
    "load", [DeepAcyclicGraph.from_dict, build_dag_from_payload]
)
def test_roots_can_share_a_child(load):
    payload = {"nodes": {"a": _task("c"), "b": _task("c"), "c": _task()}}

    first, second = load(payload, multiturn=False).root_nodes

    assert first.children[0] is second.children[0]
