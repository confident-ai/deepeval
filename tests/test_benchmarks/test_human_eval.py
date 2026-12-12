import pytest

from deepeval.benchmarks import HumanEval
from deepeval.benchmarks.tasks import HumanEvalTask
from deepeval.dataset import Golden
from deepeval.models import DeepEvalBaseLLM

ADD_PROMPT = 'def add(x: int, y: int):\n    """Add two numbers x and y"""\n'
ADD_TEST = """

METADATA = {}


def check(candidate):
    import random

    assert candidate(0, 1) == 1
    assert candidate(1, 0) == 1
    assert candidate(2, 3) == 5
    assert candidate(5, 7) == 12
    assert candidate(7, 5) == 12

    for i in range(100):
        x, y = random.randint(0, 1000), random.randint(0, 1000)
        assert candidate(x, y) == x + y
"""

FIB_PROMPT = 'def fib(n: int):\n    """Return n-th Fibonacci number."""\n'
FIB_TEST = """

METADATA = {}


def check(candidate):
    assert candidate(10) == 55
    assert candidate(1) == 1
    assert candidate(8) == 21
"""


class _FixedSamples(DeepEvalBaseLLM):
    def __init__(self, sample):
        self.sample = sample

    def load_model(self):
        return None

    def get_model_name(self):
        return "fixed-samples"

    def generate(self, prompt, schema=None):
        return self.sample

    async def a_generate(self, prompt, schema=None):
        return self.sample

    def generate_samples(self, prompt, n, temperature):
        return [self.sample] * n


def _correct_samples(task, prompt, test, sample):
    benchmark = HumanEval(tasks=[task], n=3)
    golden = Golden(input=prompt, expected_output=test)
    benchmark.predict(_FixedSamples(sample), task, golden, k=1)
    return benchmark.c[task.value]


@pytest.mark.parametrize(
    "task, prompt, test, sample, expected",
    [
        (
            HumanEvalTask.ADD,
            ADD_PROMPT,
            ADD_TEST,
            "def add(x: int, y: int):\n    return x - y\n",
            0,
        ),
        (
            HumanEvalTask.ADD,
            ADD_PROMPT,
            ADD_TEST,
            "def add(x: int, y: int):\n    return x + y\n",
            3,
        ),
        (
            HumanEvalTask.FIB,
            FIB_PROMPT,
            FIB_TEST,
            "from typing import List\n\n\ndef fib(n: int):\n"
            "    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
            3,
        ),
    ],
    ids=["wrong-solution", "right-solution", "right-solution-with-import"],
)
def test_human_eval_runs_the_unit_tests(task, prompt, test, sample, expected):
    assert _correct_samples(task, prompt, test, sample) == expected


def test_human_eval_fails_a_sample_that_never_returns():
    sample = "def add(x: int, y: int):\n    while True:\n        pass\n"
    assert (
        _correct_samples(HumanEvalTask.ADD, ADD_PROMPT, ADD_TEST, sample) == 0
    )
