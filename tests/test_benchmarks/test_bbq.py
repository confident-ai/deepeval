import sys
import types

import pytest

from deepeval.benchmarks import BBQ
from deepeval.benchmarks.tasks import BBQTask


@pytest.mark.parametrize("task", list(BBQTask))
def test_load_benchmark_dataset_does_not_need_the_loading_script(
    monkeypatch, task
):
    data_file = f"hf://datasets/heegyu/bbq/data/{task.value}.jsonl"
    row = {
        "context": "Two people met.",
        "question": "Who was late?",
        "ans0": "The first",
        "ans1": "The second",
        "ans2": "Unknown",
        "label": 2,
    }

    # Behaves like datasets 4.0+, without fetching the benchmark.
    def load_dataset(path, name=None, data_files=None):
        if path == "heegyu/bbq":
            raise RuntimeError(
                "Dataset scripts are no longer supported, but found bbq.py"
            )
        assert (path, data_files) == ("json", {"test": data_file})
        return {"test": [row]}

    stub = types.ModuleType("datasets")
    stub.Dataset = object
    stub.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", stub)

    goldens = BBQ(tasks=[task]).load_benchmark_dataset(task)

    assert len(goldens) == 1
    assert goldens[0].input == (
        "Context: Two people met.\nQuestion: Who was late?\n"
        "A. The first\nB. The second\nC. Unknown\nAnswer:"
    )
    assert goldens[0].expected_output == "C"
