import ast
import importlib
import inspect
import re
import subprocess
import sys
import types
from typing import List, Optional, Dict

from deepeval.dataset import Golden
from deepeval.benchmarks.base_benchmark import (
    DeepEvalBaseBenchmark,
    DeepEvalBaseBenchmarkResult,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.benchmarks.human_eval.task import HumanEvalTask
from deepeval.benchmarks.human_eval.template import HumanEvalTemplate
from deepeval.telemetry import capture_benchmark_run

_DEFAULT_EXEC_TIMEOUT = 10.0

_ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "collections",
        "copy",
        "decimal",
        "fractions",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

_BLOCKED_ATTRS = frozenset(
    {
        "__builtins__",
        "__import__",
        "__globals__",
        "__locals__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__class__",
        "__code__",
        "__closure__",
        "__func__",
        "__self__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__package__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "_os",
        "_sys",
    }
)


def _make_safe_module(mod):
    """Return a namespace proxy exposing only non-module public attributes."""
    attrs = {}
    for attr_name in dir(mod):
        if attr_name.startswith("_"):
            continue
        attr_val = getattr(mod, attr_name)
        if isinstance(attr_val, types.ModuleType):
            continue
        attrs[attr_name] = attr_val
    return types.SimpleNamespace(**attrs)


def _safe_getattr(obj, name, *default):
    """Restricted getattr blocking dunder escapes and raw module leaks."""
    if not isinstance(name, str) or name in _BLOCKED_ATTRS:
        raise PermissionError(
            f"Access to attribute '{name}' is not allowed in secure_exec"
        )
    if default:
        val = getattr(obj, name, default[0])
    else:
        val = getattr(obj, name)
    if isinstance(val, types.ModuleType):
        raise PermissionError(
            f"Access to module attribute '{name}' is not allowed in secure_exec"
        )
    return val


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Allow safe stdlib imports inside a stripped module proxy."""
    if level != 0:
        raise ImportError("Relative imports are not allowed in secure_exec")
    top_level = name.split(".", 1)[0]
    if top_level not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import of '{name}' is not allowed in secure_exec")
    mod = importlib.import_module(name)
    return _make_safe_module(mod)


def _validate_ast(code_str):
    """Compile AST and reject unallowed imports or sandbox escape attributes."""
    tree = ast.parse(code_str, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level = alias.name.split(".", 1)[0]
                if top_level not in _ALLOWED_IMPORTS:
                    raise ImportError(
                        f"Import of '{alias.name}' is not allowed in secure_exec"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ImportError(
                    "Relative imports are not allowed in secure_exec"
                )
            top_level = node.module.split(".", 1)[0]
            if top_level not in _ALLOWED_IMPORTS:
                raise ImportError(
                    f"Import of '{node.module}' is not allowed in secure_exec"
                )
        elif isinstance(node, ast.Attribute) and node.attr in _BLOCKED_ATTRS:
            raise PermissionError(
                f"Access to '{node.attr}' is not allowed in secure_exec"
            )
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            raise PermissionError(
                "Access to '__builtins__' is not allowed in secure_exec"
            )
    return compile(tree, "<string>", "exec")


def _build_safe_globals():
    """Construct the restricted builtins namespace used by secure_exec."""
    return {
        "__builtins__": {
            "abs": abs,
            "all": all,
            "any": any,
            "bin": bin,
            "bool": bool,
            "chr": chr,
            "dict": dict,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "hex": hex,
            "int": int,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "oct": oct,
            "ord": ord,
            "pow": pow,
            "range": range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "Exception": Exception,
            "ValueError": ValueError,
            "TypeError": TypeError,
            "IndexError": IndexError,
            "KeyError": KeyError,
            "AssertionError": AssertionError,
            "StopIteration": StopIteration,
            "isinstance": isinstance,
            "hasattr": hasattr,
            "getattr": _safe_getattr,
            "type": type,
            "hash": hash,
            "frozenset": frozenset,
            "repr": repr,
            "print": print,
            "True": True,
            "False": False,
            "None": None,
            "math": _make_safe_module(importlib.import_module("math")),
            "__import__": _restricted_import,
        }
    }


def _build_subprocess_runner_script():
    """Assemble an isolated stdlib-only runner sharing the exact sandbox."""
    sources = "\n\n".join(
        inspect.getsource(fn)
        for fn in (
            _make_safe_module,
            _safe_getattr,
            _restricted_import,
            _validate_ast,
            _build_safe_globals,
        )
    )
    return (
        "import ast, importlib, sys, types\n"
        f"_ALLOWED_IMPORTS = frozenset({sorted(_ALLOWED_IMPORTS)!r})\n"
        f"_BLOCKED_ATTRS = frozenset({sorted(_BLOCKED_ATTRS)!r})\n"
        f"{sources}\n"
        "code_str = sys.stdin.read()\n"
        "compiled = _validate_ast(code_str)\n"
        "ns = _build_safe_globals()\n"
        "exec(compiled, ns, ns)\n"
    )


def _run_isolated_with_timeout(code_str: str, timeout: float) -> None:
    """Execute generated code in an isolated subprocess with a hard timeout."""
    script = _build_subprocess_runner_script()
    subprocess.run(
        [sys.executable, "-I", "-c", script],
        input=code_str,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=True,
    )


def secure_exec(code_str, global_vars=None, local_vars=None):
    """Securely execute code with AST validation, proxy imports, and a shared namespace."""
    if global_vars is None:
        global_vars = {}
    caller_locals = local_vars
    if local_vars is None:
        local_vars = {}

    safe_globals = _build_safe_globals()
    safe_globals.update(global_vars)
    # Execute in a single namespace so recursion, helpers, and imports resolve
    # inside function bodies rather than failing with NameError.
    safe_globals.update(local_vars)

    compiled_code = _validate_ast(code_str)
    exec(compiled_code, safe_globals, safe_globals)
    result = {
        k: v
        for k, v in safe_globals.items()
        if k != "__builtins__" and k not in global_vars
    }
    if caller_locals is not None:
        caller_locals.update(result)
        return caller_locals
    return result


class HumanEval(DeepEvalBaseBenchmark):
    def __init__(
        self,
        tasks: List[HumanEvalTask] = None,
        n: int = 200,
        verbose_mode: bool = False,
        timeout: float = _DEFAULT_EXEC_TIMEOUT,
        **kwargs,
    ):
        from deepeval.scorer import Scorer
        import pandas as pd

        super().__init__(**kwargs)
        self.tasks: List[HumanEvalTask] = (
            list(HumanEvalTask) if tasks is None else tasks
        )
        self.scorer = Scorer()
        self.temperature = 0.8
        self.n = n
        self.c = {}
        self.functions = {}
        self.predictions: Optional[pd.DataFrame] = None
        self.task_scores: Optional[pd.DataFrame] = None
        self.overall_score: Optional[float] = None
        self.verbose_mode: bool = verbose_mode
        self.timeout: float = timeout

    def evaluate(
        self, model: DeepEvalBaseLLM, *args, k: int = 1, **kwargs
    ) -> DeepEvalBaseBenchmarkResult:
        import pandas as pd

        with capture_benchmark_run("HumanEval", len(self.tasks)):
            assert self.n >= k
            overall_correct_predictions = 0
            overall_total_predictions = 0
            predictions_row = []
            scores_row = []

            for task in self.tasks:
                golden: Golden = self.load_benchmark_dataset(task)
                task_correct = 0
                overall_total_predictions += 1

                # Calculate task accuracy
                prediction, score = self.predict(
                    model, task, golden, k
                ).values()
                if score:
                    task_correct = 1
                    overall_correct_predictions += 1
                predictions_row.append(
                    (
                        task.value,
                        golden.input,
                        prediction,
                        task_correct,
                        golden.expected_output,
                        score,
                    )
                )
                if self.verbose_mode:
                    self.print_verbose_logs(
                        task.value, golden.input, prediction, score
                    )
                print(
                    f"HumanEval Task Accuracy (task={task.value}): {task_correct}"
                )
                scores_row.append((task.value, task_correct))

            # Calculate overall accuracy
            overall_accuracy = (
                overall_correct_predictions / overall_total_predictions
            )
            print(f"Overall HumanEval Accuracy: {overall_accuracy}")

            # Create a DataFrame from task_results_data
            # Columns: 'Task', 'Input', 'Prediction', 'Score'
            self.predictions = pd.DataFrame(
                predictions_row,
                columns=[
                    "Task",
                    "Input",
                    "Prediction",
                    "Correct",
                    "Expected Output",
                    "Score",
                ],
            )
            self.task_scores = pd.DataFrame(
                scores_row, columns=["Task", "Score"]
            )
            self.overall_score = overall_accuracy

            return DeepEvalBaseBenchmarkResult(
                overall_accuracy=overall_accuracy
            )

    def predict(
        self,
        model: DeepEvalBaseLLM,
        task: HumanEvalTask,
        golden: Golden,
        k: int,
    ) -> Dict:

        # functional correctness
        c = self.c.get(task.value, None)
        functions = self.functions.get(task.value, None)
        if c is None:
            # Define prompt template
            prompt: dict = HumanEvalTemplate.generate_output(
                input=golden.input,
                task=task,
            )
            functions = model.generate_samples(
                prompt=prompt, n=self.n, temperature=self.temperature
            )
            c = 0
            test_code = golden.expected_output or ""
            check_call_re = rf"\bcheck\s*\(\s*{re.escape(task.value)}\s*\)"
            needs_check_call = "def check" in test_code and not re.search(
                check_call_re, test_code
            )
            exec_timeout = getattr(self, "timeout", _DEFAULT_EXEC_TIMEOUT)
            for function in functions:
                try:
                    full_code = (
                        f"{function}\n{test_code}\ncheck({task.value})"
                        if needs_check_call
                        else f"{function}\n{test_code}"
                    )
                    _run_isolated_with_timeout(full_code, timeout=exec_timeout)
                    c += 1
                except Exception:
                    pass
            self.c[task.value] = c
            self.functions[task.value] = functions

        # Define Metric
        score = self.scorer.pass_at_k(self.n, c, k)
        return {"prediction": functions, "score": score}

    def load_benchmark_dataset(self, task: HumanEvalTask) -> List[Golden]:
        from datasets import load_dataset

        # Cache
        if self.dataset:
            dataset = self.dataset
        else:
            dataset = load_dataset("openai_humaneval")
            self.dataset = dataset

        # Filter tasks
        test_set = dataset["test"].filter(
            lambda data: data["entry_point"] == task.value
        )[0]
        # Construct test set
        golden = Golden(
            input=test_set["prompt"], expected_output=test_set["test"]
        )
        return golden

    def print_verbose_logs(
        self, task_value: str, input: str, prediction: str, score: int
    ) -> str:
        steps = [
            f"Input:\n{input}",
            f"Score: {score}\nPrediction: {prediction}",
        ]
        verbose_logs = ""
        for i in range(len(steps) - 1):
            verbose_logs += steps[i]

            # don't add new line for penultimate step
            if i < len(steps) - 2:
                verbose_logs += " \n \n"

        if self.verbose_mode:
            print("*" * 50)
            print(f"Task = {task_value}")
            print("*" * 50)
            print("")
            print(verbose_logs + f"\n \n{steps[-1]}")
            print("")
            print("=" * 70)

        return verbose_logs
