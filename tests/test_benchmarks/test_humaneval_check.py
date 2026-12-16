"""HumanEval must run the dataset's own check() before counting a sample."""

from deepeval.benchmarks.human_eval.human_eval import HumanEval
from deepeval.benchmarks.human_eval.task import HumanEvalTask
from deepeval.dataset import Golden

CHECK = "def check(candidate):\n    assert candidate(3) == 4\n"


class _StubModel:
    def __init__(self, functions):
        self._functions = functions

    def generate_samples(self, prompt, n, temperature):
        return self._functions


def _score(functions):
    benchmark = HumanEval(n=1)
    golden = Golden(input="truncate a number", expected_output=CHECK)
    return benchmark.predict(
        _StubModel(functions), HumanEvalTask.TRUNCATE_NUMBER, golden, k=1
    )["score"]


def test_wrong_function_scores_zero():
    assert _score(["def truncate_number(x):\n    return x\n"]) == 0.0


def test_correct_function_scores_one():
    assert _score(["def truncate_number(x):\n    return 4\n"]) == 1.0


def test_function_that_does_not_define_the_entry_point_scores_zero():
    assert _score(["def something_else(x):\n    return 4\n"]) == 0.0


def test_recursive_candidate_scores_one():
    """A recursive solution must find its own name when check() calls it."""
    code = "def truncate_number(x):\n    return 4 if x < 1 else truncate_number(x - 1)\n"
    assert _score([code]) == 1.0


def test_endless_loop_is_counted_incorrect():
    """A candidate that never returns is stopped and scored incorrect."""
    benchmark = HumanEval(n=1, sample_timeout=1.0)
    golden = Golden(input="truncate a number", expected_output=CHECK)
    score = benchmark.predict(
        _StubModel(
            ["def truncate_number(x):\n    while True:\n        pass\n"]
        ),
        HumanEvalTask.TRUNCATE_NUMBER,
        golden,
        k=1,
    )["score"]
    assert score == 0.0
