"""Offline regression tests for HumanEval assertion execution and secure_exec."""

import time

import pytest

from deepeval.benchmarks.human_eval.human_eval import HumanEval, secure_exec
from deepeval.benchmarks.human_eval.task import HumanEvalTask
from deepeval.dataset import Golden
from deepeval.scorer import Scorer


class _StubModel:
    def __init__(self, samples):
        self._samples = samples

    def generate_samples(self, prompt, n, temperature):
        return self._samples[:n]


def _make_humaneval(n: int = 1) -> HumanEval:
    bench = HumanEval.__new__(HumanEval)
    bench.n = n
    bench.temperature = 0.0
    bench.c = {}
    bench.functions = {}
    bench.scorer = Scorer()
    return bench


def test_humaneval_fails_wrong_function_when_check_runs():
    bench = _make_humaneval()
    golden = Golden(
        input="def add(x: int, y: int) -> int:\n    pass\n",
        expected_output=(
            "def check(candidate):\n"
            "    assert candidate(2, 3) == 5\n"
            "    assert candidate(-1, 1) == 0\n"
        ),
    )
    wrong_model = _StubModel(
        ["def add(x: int, y: int) -> int:\n    return 999"]
    )
    res = bench.predict(wrong_model, HumanEvalTask.ADD, golden, k=1)
    assert res["score"] == 0.0


def test_humaneval_passes_correct_function_with_typing_import():
    bench = _make_humaneval()
    golden = Golden(
        input=(
            "from typing import List\n\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        ),
        expected_output=(
            "def check(candidate):\n"
            "    assert candidate([1.0, 2.0, 3.0], 0.5) is False\n"
            "    assert candidate([1.0, 2.0, 2.1], 0.5) is True\n"
        ),
    )
    good_code = (
        "from typing import List\n\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    for i, a in enumerate(numbers):\n"
        "        for b in numbers[i + 1:]:\n"
        "            if abs(a - b) < threshold:\n"
        "                return True\n"
        "    return False\n"
    )
    res = bench.predict(
        _StubModel([good_code]),
        HumanEvalTask.HAS_CLOSE_ELEMENTS,
        golden,
        k=1,
    )
    assert res["score"] == 1.0


def test_humaneval_supports_recursive_functions_via_shared_namespace():
    bench = _make_humaneval()
    golden = Golden(
        input="def fib(n: int) -> int:\n",
        expected_output=(
            "def check(candidate):\n"
            "    assert candidate(0) == 0\n"
            "    assert candidate(1) == 1\n"
            "    assert candidate(6) == 8\n"
        ),
    )
    rec_code = (
        "def fib(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
    )
    res = bench.predict(_StubModel([rec_code]), HumanEvalTask.FIB, golden, k=1)
    assert res["score"] == 1.0


def test_secure_exec_blocks_unsafe_imports_and_preserves_local_vars():
    with pytest.raises(ImportError):
        secure_exec("import os\nx = os.getcwd()")

    out = {}
    returned = secure_exec("x = 2 + 3", local_vars=out)
    assert returned is out
    assert out["x"] == 5


def test_secure_exec_blocks_module_builtins_and_dunder_escapes():
    escapes = [
        "import typing\nx = typing.__builtins__['__import__']('os')",
        "import typing\nx = getattr(typing, '__builtins__')",
        "import typing\nx = typing.sys",
        "import random\nx = random._os",
        "x = ().__class__.__bases__[0].__subclasses__()",
    ]
    for payload in escapes:
        with pytest.raises((PermissionError, AttributeError)):
            secure_exec(payload)


def test_humaneval_timeout_fails_infinite_loop_promptly():
    bench = _make_humaneval()
    bench.timeout = 0.5
    golden = Golden(
        input="def add(x: int, y: int) -> int:\n    pass\n",
        expected_output=(
            "def check(candidate):\n" "    assert candidate(2, 3) == 5\n"
        ),
    )
    infinite_model = _StubModel(
        ["def add(x: int, y: int) -> int:\n    while True:\n        pass"]
    )
    t0 = time.monotonic()
    res = bench.predict(infinite_model, HumanEvalTask.ADD, golden, k=1)
    elapsed = time.monotonic() - t0
    assert res["score"] == 0.0
    assert elapsed < 4.0
