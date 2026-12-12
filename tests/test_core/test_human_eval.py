from unittest.mock import Mock

from deepeval.benchmarks import HumanEval
from deepeval.benchmarks.base_benchmark import DeepEvalBaseBenchmark
from deepeval.benchmarks.tasks import HumanEvalTask
from deepeval.dataset import Golden


def test_human_eval_reuses_samples_only_for_the_same_model(monkeypatch):
    # The dataset is supplied below. The core CI environment omits datasets.
    monkeypatch.setattr(DeepEvalBaseBenchmark, "__init__", lambda self: None)
    benchmark = HumanEval(tasks=[HumanEvalTask.ADD], n=2)
    monkeypatch.setattr(
        benchmark,
        "load_benchmark_dataset",
        lambda task: Golden(
            input="def add(a, b):", expected_output="assert add(2, 3) == 5"
        ),
    )
    correct_code = "def add(a, b): return a + b"
    incorrect_code = "def add(a, b): return a - b"
    first_model = Mock()
    first_model.generate_samples.return_value = [correct_code] * 2
    second_model = Mock()
    second_model.generate_samples.return_value = [incorrect_code] * 2

    assert benchmark.evaluate(first_model, k=1).overall_accuracy == 1
    assert benchmark.evaluate(first_model, k=2).overall_accuracy == 1
    first_model.generate_samples.assert_called_once()

    assert benchmark.evaluate(second_model, k=1).overall_accuracy == 0
    second_model.generate_samples.assert_called_once()
    assert benchmark.predictions.iloc[0]["Prediction"] == [incorrect_code] * 2
