"""Offline HumanEval regressions using deterministic model completions."""

import pytest

from deepeval.benchmarks import HumanEval
from deepeval.benchmarks.tasks import HumanEvalTask


ADD_PAIR = {
    "task_id": "HumanEval/53",
    "entry_point": "add",
    "prompt": "def add(x, y):",
    "test": "assert add(2, 3) == 5",
}
ADD_LIST = {
    "task_id": "HumanEval/85",
    "entry_point": "add",
    "prompt": "def add(lst):",
    "test": "assert add([4, 2, 6, 7]) == 2",
}
F = {
    "task_id": "HumanEval/106",
    "entry_point": "f",
    "prompt": "def f(n):",
    "test": "assert f(1) == [1]",
}


class _FixedModel:
    def __init__(self):
        self.prompts = []

    def generate_samples(self, prompt, n, temperature):
        self.prompts.append(prompt)
        if "def f(n)" in prompt:
            return ["def f(n): return [1]"] * n
        return [f"def add(x, y): return x + y  # call {len(self.prompts)}"] * n


def _dataset(rows):
    datasets = pytest.importorskip("datasets")
    return {"test": datasets.Dataset.from_list(rows)}


def test_loader_preserves_problem_ids_for_the_selected_function():
    # Exercise the loader even when the optional datasets package is absent.
    benchmark = HumanEval.__new__(HumanEval)
    benchmark.dataset = {"test": [ADD_PAIR, F, ADD_LIST]}

    problems = benchmark.load_benchmark_dataset(HumanEvalTask.ADD)

    assert [p.id for p in problems] == ["HumanEval/53", "HumanEval/85"]


@pytest.mark.parametrize("rows", [[ADD_PAIR, ADD_LIST], [ADD_LIST, ADD_PAIR]])
def test_add_scores_both_problems_in_either_order(rows):
    benchmark = HumanEval(
        tasks=[HumanEvalTask.ADD], n=2, dataset=_dataset([*rows, F])
    )
    model = _FixedModel()

    result = benchmark.evaluate(model, k=1)

    assert result.overall_accuracy == 0.5
    assert benchmark.predictions["Task"].tolist() == ["add", "add"]
    assert benchmark.predictions.set_index("Task ID")["Score"].to_dict() == {
        "HumanEval/53": 1,
        "HumanEval/85": 0,
    }
    assert len(model.prompts) == 2
    samples = benchmark.predictions["Prediction"].tolist()
    assert samples[0] != samples[1]

    # A different k should reuse each problem's samples independently.
    assert benchmark.evaluate(model, k=2).overall_accuracy == 0.5
    assert len(model.prompts) == 2
    assert benchmark.predictions["Prediction"].tolist() == samples


def test_default_selection_counts_problems_including_f():
    benchmark = HumanEval(n=1, dataset=_dataset([ADD_PAIR, ADD_LIST, F]))

    benchmark.evaluate(_FixedModel())

    assert HumanEvalTask.F.value == "f"
    assert benchmark.overall_score == pytest.approx(2 / 3)
    assert benchmark.task_scores.set_index("Task ID")["Score"].to_dict() == {
        "HumanEval/53": 1,
        "HumanEval/85": 0,
        "HumanEval/106": 1,
    }


def test_custom_rows_without_task_ids_do_not_share_samples():
    rows = [
        {k: v for k, v in row.items() if k != "task_id"}
        for row in (ADD_PAIR, ADD_LIST)
    ]
    benchmark = HumanEval(
        tasks=[HumanEvalTask.ADD], n=1, dataset=_dataset(rows)
    )
    assert benchmark.evaluate(_FixedModel()).overall_accuracy == 0.5


def test_no_matching_problems_does_not_call_the_model():
    benchmark = HumanEval(tasks=[HumanEvalTask.ADD], n=1, dataset=_dataset([F]))
    model = _FixedModel()

    with pytest.raises(ValueError, match="No HumanEval problems"):
        benchmark.evaluate(model)
    assert not model.prompts
