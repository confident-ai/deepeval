from unittest.mock import Mock

import pytest

from deepeval.benchmarks import HumanEval
from deepeval.benchmarks.tasks import HumanEvalTask


@pytest.mark.parametrize("reverse", [False, True])
def test_humaneval_scores_every_problem_with_the_selected_entry_point(reverse):
    datasets = pytest.importorskip("datasets")
    rows = [
        {
            "task_id": "HumanEval/53",
            "entry_point": "add",
            "prompt": "def add(x, y):",
            "test": "assert add(3, 4) == 7",
        },
        {
            "task_id": "HumanEval/85",
            "entry_point": "add",
            "prompt": "def add(values):",
            "test": "assert add([9, 4, 7]) == 4",
        },
        {
            "task_id": "HumanEval/106",
            "entry_point": "f",
            "prompt": "def f(n):",
            "test": "assert f(0) == []",
        },
    ]
    if reverse:
        rows.reverse()
    benchmark = HumanEval(
        tasks=[HumanEvalTask.ADD],
        n=1,
        dataset={"test": datasets.Dataset.from_list(rows)},
    )
    model = Mock()
    model.generate_samples.return_value = ["def add(x, y): return x + y"]

    result = benchmark.evaluate(model, k=1)

    assert model.generate_samples.call_count == 2
    assert benchmark.predictions["Correct"].tolist() == (
        [0, 1] if reverse else [1, 0]
    )
    scores = benchmark.task_scores
    assert list(scores.columns) == ["Task", "Score", "Task ID"]
    assert scores.set_index("Task ID")["Score"].to_dict() == {
        "HumanEval/53": 1,
        "HumanEval/85": 0,
    }
    assert result.overall_accuracy == 0.5


def test_humaneval_includes_the_entry_point_for_problem_106():
    assert "f" in {task.value for task in HumanEvalTask}
