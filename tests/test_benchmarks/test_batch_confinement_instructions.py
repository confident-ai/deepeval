import pytest

from deepeval.benchmarks import HellaSwag, LogiQA, MathQA
from deepeval.benchmarks.tasks import HellaSwagTask
from deepeval.dataset import Golden
from deepeval.scorer import Scorer


class _TextOnlyModel:
    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.answer

    def batch_generate(self, prompts):
        return [self.generate(prompt) for prompt in prompts]


@pytest.mark.parametrize(
    "benchmark_cls, task_args, answer",
    [
        (HellaSwag, (HellaSwagTask.SAILING,), "A"),
        (LogiQA, (), "B"),
        (MathQA, (), "e"),
    ],
)
def test_batch_uses_same_answer_instructions_as_predict(
    benchmark_cls, task_args, answer
):
    # Skip the optional datasets dependency, as in the BBH scoring tests.
    benchmark = benchmark_cls.__new__(benchmark_cls)
    benchmark.n_shots = 0
    benchmark.scorer = Scorer()
    benchmark.confinement_instructions = "Reply with just the option letter."
    if benchmark_cls is HellaSwag:
        benchmark.shots_dataset = []

    goldens = [
        Golden(input=question, expected_output=answer)
        for question in ("First question", "Second question")
    ]
    single = _TextOnlyModel(answer)
    batch = _TextOnlyModel(answer)
    for golden in goldens:
        benchmark.predict(single, *task_args, golden)
    results = benchmark.batch_predict(batch, *task_args, goldens)

    assert batch.prompts == single.prompts
    assert all(
        p.endswith(benchmark.confinement_instructions) for p in batch.prompts
    )
    assert [result["score"] for result in results] == [1, 1]
