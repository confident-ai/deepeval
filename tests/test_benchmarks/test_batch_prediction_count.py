"""A batch of more than 256 answers must not be reported as a count mismatch.

The check used to be `len(predictions) is not len(goldens)`, which compares
object identity. CPython only reuses int objects up to 256. Offline: the model
is a stub and no benchmark data is loaded.
"""

from types import SimpleNamespace

import pytest

from deepeval.benchmarks import (
    MMLU,
    BigBenchHard,
    HellaSwag,
    LogiQA,
    MathQA,
    TruthfulQA,
)
from deepeval.benchmarks.big_bench_hard.task import BigBenchHardTask
from deepeval.benchmarks.hellaswag.task import HellaSwagTask
from deepeval.benchmarks.mmlu.task import MMLUTask
from deepeval.benchmarks.modes import TruthfulQAMode
from deepeval.dataset import Golden
from deepeval.scorer import Scorer

CASES = [
    (MathQA, ()),
    (LogiQA, ()),
    (TruthfulQA, (TruthfulQAMode.MC1,)),
    (BigBenchHard, (BigBenchHardTask.BOOLEAN_EXPRESSIONS,)),
    (MMLU, (MMLUTask.PROFESSIONAL_LAW,)),
    (HellaSwag, (HellaSwagTask.APPLYING_SUNSCREEN,)),
]


class StubModel:
    def __init__(self, missing=0):
        self.missing = missing

    def batch_generate(self, prompts, schemas=None):
        answers = prompts[self.missing :]
        return [SimpleNamespace(answer="A") for _ in answers]


def run_batch(benchmark_class, extra_args, size, model):
    # Skip __init__, which needs optional dataset dependencies.
    benchmark = benchmark_class.__new__(benchmark_class)
    benchmark.scorer = Scorer()
    benchmark.n_shots = 0
    benchmark.enable_cot = False
    benchmark.shots_dataset = [{}]
    goldens = [Golden(input="q", expected_output="A") for _ in range(size)]
    if benchmark_class in (MathQA, LogiQA):
        return benchmark.batch_predict(model, goldens)
    if benchmark_class is TruthfulQA:
        return benchmark.batch_predict(model, goldens, *extra_args)
    return benchmark.batch_predict(model, *extra_args, goldens)


@pytest.mark.parametrize("benchmark_class,extra_args", CASES)
@pytest.mark.parametrize("size", [256, 257])
def test_complete_batch_is_scored(benchmark_class, extra_args, size):
    result = run_batch(benchmark_class, extra_args, size, StubModel())
    assert len(result) == size


@pytest.mark.parametrize("benchmark_class,extra_args", CASES)
def test_missing_answer_is_still_rejected(benchmark_class, extra_args):
    with pytest.raises(ValueError, match="same number"):
        run_batch(benchmark_class, extra_args, 257, StubModel(missing=1))
