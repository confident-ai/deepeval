from collections import defaultdict
from functools import cached_property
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


def secure_exec(code_str, global_vars=None, local_vars=None):
    """Securely execute code with restricted globals and locals."""
    if global_vars is None:
        global_vars = {}
    if local_vars is None:
        local_vars = {}

    # Create a restricted globals dictionary with only safe built-ins
    safe_globals = {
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
            "getattr": getattr,
            "type": type,
            "hash": hash,
            "frozenset": frozenset,
            "repr": repr,
            "print": print,
            "True": True,
            "False": False,
            "None": None,
            "math": __import__("math"),
        }
    }
    safe_globals.update(global_vars)

    try:
        # Compile the code first to validate syntax
        compiled_code = compile(code_str, "<string>", "exec")
        # Execute with restricted environment
        exec(compiled_code, safe_globals, local_vars)
        return local_vars
    except Exception as e:
        raise e


class HumanEval(DeepEvalBaseBenchmark):
    def __init__(
        self,
        tasks: List[HumanEvalTask] = None,
        n: int = 200,
        verbose_mode: bool = False,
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

    def evaluate(
        self, model: DeepEvalBaseLLM, *args, k: int = 1, **kwargs
    ) -> DeepEvalBaseBenchmarkResult:
        import pandas as pd

        assert self.n >= k
        problems = [
            (task, golden)
            for task in self.tasks
            for golden in self.load_benchmark_dataset(task)
        ]
        if not problems:
            raise ValueError("No HumanEval problems match the selected tasks.")

        with capture_benchmark_run("HumanEval", len(problems)):
            overall_correct_predictions = 0
            predictions_row = []
            scores_row = []

            for task, golden in problems:
                label = (
                    f"{task.value} ({golden.id})" if golden.id else task.value
                )
                task_correct = 0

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
                        golden.id,
                    )
                )
                if self.verbose_mode:
                    self.print_verbose_logs(
                        label, golden.input, prediction, score
                    )
                print(f"HumanEval Task Accuracy (task={label}): {task_correct}")
                scores_row.append((task.value, task_correct, golden.id))

            # Calculate overall accuracy
            overall_accuracy = overall_correct_predictions / len(problems)
            print(f"Overall HumanEval Accuracy: {overall_accuracy}")

            # Create a DataFrame from task_results_data
            self.predictions = pd.DataFrame(
                predictions_row,
                columns=[
                    "Task",
                    "Input",
                    "Prediction",
                    "Correct",
                    "Expected Output",
                    "Score",
                    "Task ID",
                ],
            )
            self.task_scores = pd.DataFrame(
                scores_row, columns=["Task", "Score", "Task ID"]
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

        # Custom datasets may omit task_id. The function name alone is
        # ambiguous even within a single benchmark run.
        key = golden.id or (task.value, golden.input, golden.expected_output)
        c = self.c.get(key)
        functions = self.functions.get(key)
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
            for function in functions:
                try:
                    full_code = function + "\n" + golden.expected_output
                    secure_exec(full_code)
                    c += 1
                except AssertionError:
                    pass
                except Exception:
                    pass
            self.c[key] = c
            self.functions[key] = functions

        # Define Metric
        score = self.scorer.pass_at_k(self.n, c, k)
        return {"prediction": functions, "score": score}

    @cached_property
    def _problems_by_entry_point(self) -> Dict[str, List[Golden]]:
        if self.dataset is None:
            from datasets import load_dataset

            self.dataset = load_dataset("openai_humaneval")

        problems = defaultdict(list)
        for row in self.dataset["test"]:
            problems[row["entry_point"]].append(
                Golden(
                    id=row.get("task_id"),
                    input=row["prompt"],
                    expected_output=row["test"],
                )
            )
        return problems

    def load_benchmark_dataset(self, task: HumanEvalTask) -> List[Golden]:
        """Return every problem with the requested function name."""
        return self._problems_by_entry_point.get(task.value, [])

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
