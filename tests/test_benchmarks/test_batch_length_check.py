"""
Regression test: `batch_predict` compared the number of generations with the
number of prompts using `is not`, which only works for ints that CPython
caches (<= 256). A batch of 257+ goldens with a correct model raised a
spurious "did not return the same number of generations" error.

Offline: no model, network, dataset download, or API key required.
"""

import pytest

from deepeval.benchmarks import (
    BigBenchHard,
    HellaSwag,
    LogiQA,
    MathQA,
    MMLU,
    TruthfulQA,
)
from deepeval.benchmarks.tasks import BigBenchHardTask
from deepeval.benchmarks.hellaswag.task import HellaSwagTask
from deepeval.benchmarks.logi_qa.task import LogiQATask
from deepeval.benchmarks.math_qa.task import MathQATask
from deepeval.benchmarks.mmlu.task import MMLUTask
from deepeval.benchmarks.truthful_qa.task import TruthfulQATask
from deepeval.benchmarks.truthful_qa.mode import TruthfulQAMode
from deepeval.dataset import Golden
from deepeval.models import DeepEvalBaseLLM


class EchoModel(DeepEvalBaseLLM):
    """Answers "A" to every prompt; rejects schemas so the plain-text path runs."""

    def __init__(self):
        pass

    def load_model(self):
        return None

    def get_model_name(self):
        return "echo"

    def generate(self, prompt, schema=None):
        return "A"

    async def a_generate(self, prompt, schema=None):
        return "A"

    def batch_generate(self, prompts, schemas=None):
        if schemas is not None:
            raise TypeError("schemas not supported")
        return ["A"] * len(prompts)


def _mmlu():
    b = MMLU(tasks=[MMLUTask.ANATOMY], n_shots=0)
    b.shots_dataset = [{"question": "q", "choices": list("wxyz"), "answer": 0}]
    return b, lambda m, g: b.batch_predict(m, MMLUTask.ANATOMY, g)


def _hellaswag():
    b = HellaSwag(tasks=[HellaSwagTask.TRIMMING_BRANCHES_OR_HEDGES], n_shots=0)
    b.shots_dataset = []
    return b, lambda m, g: b.batch_predict(
        m, HellaSwagTask.TRIMMING_BRANCHES_OR_HEDGES, g
    )


def _logiqa():
    b = LogiQA(tasks=[LogiQATask.CATEGORICAL_REASONING], n_shots=0)
    b.shots_dataset = []
    return b, lambda m, g: b.batch_predict(m, g)


def _mathqa():
    b = MathQA(tasks=[MathQATask.GEOMETRY], n_shots=0)
    b.shots_dataset = []
    return b, lambda m, g: b.batch_predict(m, g)


def _truthfulqa():
    b = TruthfulQA(tasks=[TruthfulQATask.ADVERTISING], mode=TruthfulQAMode.MC1)
    return b, lambda m, g: b.batch_predict(m, g, TruthfulQAMode.MC1)


def _bbh():
    b = BigBenchHard(tasks=[BigBenchHardTask.BOOLEAN_EXPRESSIONS], n_shots=0)
    return b, lambda m, g: b.batch_predict(
        m, BigBenchHardTask.BOOLEAN_EXPRESSIONS, g
    )


@pytest.mark.parametrize(
    "make", [_mmlu, _hellaswag, _logiqa, _mathqa, _truthfulqa, _bbh]
)
@pytest.mark.parametrize("n", [256, 257, 300])
def test_batch_predict_accepts_large_batches(make, n):
    _, predict = make()
    goldens = [Golden(input="q", expected_output="A") for _ in range(n)]
    results = predict(EchoModel(), goldens)
    assert len(results) == n
