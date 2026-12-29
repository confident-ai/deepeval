import pytest

from deepeval.benchmarks import BigBenchHard
from deepeval.benchmarks.base_benchmark import DeepEvalBaseBenchmark
from deepeval.benchmarks.tasks import BigBenchHardTask
from deepeval.dataset import Golden


class _FreeTextModel:
    def __init__(self, responses):
        self.responses = responses

    def batch_generate(self, prompts):
        assert len(prompts) == len(self.responses)
        return self.responses


@pytest.mark.parametrize(
    ("enable_cot", "responses", "expected_scores"),
    [
        (True, ["So the answer is (A).", "(A)"], [1, 1]),
        (True, ["", "  \n", "So the answer is (A)."], [0, 0, 1]),
        (False, ["  \n", "(A)"], [0, 1]),
    ],
)
def test_bbh_scores_each_free_text_batch_answer(
    monkeypatch, enable_cot, responses, expected_scores
):
    task = BigBenchHardTask.HYPERBATON
    # The dataset is supplied below. The core CI environment omits datasets.
    monkeypatch.setattr(DeepEvalBaseBenchmark, "__init__", lambda self: None)
    benchmark = BigBenchHard(tasks=[task], n_shots=0, enable_cot=enable_cot)
    goldens = [
        Golden(input="Which sentence is correct?", expected_output="(A)")
        for _ in responses
    ]
    monkeypatch.setattr(
        benchmark, "load_benchmark_dataset", lambda task: goldens
    )

    result = benchmark.evaluate(
        _FreeTextModel(responses), batch_size=len(responses)
    )

    assert benchmark.predictions["Correct"].tolist() == expected_scores
    assert result.overall_accuracy == pytest.approx(
        sum(expected_scores) / len(expected_scores)
    )
