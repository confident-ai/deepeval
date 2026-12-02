from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from tqdm import tqdm

from deepeval.benchmarks.base_benchmark import (
    DeepEvalBaseBenchmark,
    DeepEvalBaseBenchmarkResult,
)
from deepeval.benchmarks.voice_judges.task import VoiceJudgesTask
from deepeval.dataset import Golden
from deepeval.metrics.voice.utils.decision_check import (
    EVENT_DISMISS_BELOW,
    EVENT_QUESTION_KEY,
    MAX_PARALLEL_CHECKS,
)
from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.models.system_one.schema import NoulQuestion
from deepeval.telemetry import capture_benchmark_run

VOICE_JUDGES_DATASET = "confident-ai/voice-judges"
VOICE_JUDGES_CONFIG = "moments"
YES_BUT_FINE = 2


class VoiceJudgesResult(DeepEvalBaseBenchmarkResult):
    issues_caught: Optional[float]
    lookalikes_dismissed: Optional[float]
    total_cost: float


class VoiceJudges(DeepEvalBaseBenchmark):
    """Scores an audio decision model on moments from synthetic phone calls:
    it should say yes to the real issues and no to the look-alikes."""

    def __init__(
        self,
        tasks: List[VoiceJudgesTask] = None,
        n_problems_per_task: Optional[int] = None,
        verbose_mode: bool = False,
        max_concurrent: int = MAX_PARALLEL_CHECKS,
        **kwargs,
    ):
        import pandas as pd

        super().__init__(**kwargs)
        self.tasks: List[VoiceJudgesTask] = (
            list(VoiceJudgesTask) if tasks is None else tasks
        )
        self.n_problems_per_task: Optional[int] = n_problems_per_task
        self.verbose_mode: bool = verbose_mode
        self.max_concurrent: int = max_concurrent
        self.predictions: Optional[pd.DataFrame] = None
        self.task_scores: Optional[pd.DataFrame] = None
        self.metric_scores: Optional[pd.DataFrame] = None
        self.overall_score: Optional[float] = None

    def evaluate(
        self, model: DeepEvalBaseAudioDecisionModel, *args, **kwargs
    ) -> VoiceJudgesResult:
        import pandas as pd

        with capture_benchmark_run("VoiceJudges", len(self.tasks)):
            predictions_row = []
            for task in self.tasks:
                goldens = self.load_benchmark_dataset(task)
                if (
                    self.n_problems_per_task is not None
                    and self.n_problems_per_task < len(goldens)
                ):
                    goldens = goldens[: self.n_problems_per_task]
                if not goldens:
                    continue

                with ThreadPoolExecutor(
                    max_workers=self.max_concurrent
                ) as pool:
                    results = list(
                        tqdm(
                            pool.map(
                                lambda golden: self.predict(model, golden),
                                goldens,
                            ),
                            total=len(goldens),
                            desc=f"Processing {task.value}",
                        )
                    )

                for idx, (golden, result) in enumerate(zip(goldens, results)):
                    metadata = golden.additional_metadata
                    predictions_row.append(
                        (
                            task.value,
                            metadata["moment_id"],
                            metadata["metric"],
                            metadata["kind"],
                            metadata["caller_side"],
                            metadata["human_answer"],
                            golden.input,
                            result["probability"],
                            result["prediction"],
                            golden.expected_output,
                            result["correct"],
                            result["cost"],
                        )
                    )
                    if self.verbose_mode:
                        self.print_verbose_logs(idx, task.value, golden, result)

                task_accuracy = sum(r["correct"] for r in results) / len(
                    results
                )
                print(
                    f"VoiceJudges Task Accuracy (task={task.value}): {task_accuracy}"
                )

            self.predictions = pd.DataFrame(
                predictions_row,
                columns=[
                    "Task",
                    "Moment ID",
                    "Metric",
                    "Kind",
                    "Caller Side",
                    "Human Answer",
                    "Input",
                    "Probability",
                    "Prediction",
                    "Expected Output",
                    "Correct",
                    "Cost",
                ],
            )
            self.task_scores = _scores(self.predictions, "Task")
            self.metric_scores = _scores(self.predictions, "Metric")
            overall = _score(self.predictions)
            self.overall_score = overall["Score"]

            caller_side = _score(
                self.predictions[self.predictions["Caller Side"]]
            )
            yes_but_fine = _score(
                self.predictions[
                    (self.predictions["Human Answer"] == YES_BUT_FINE)
                    & (self.predictions["Expected Output"] == "no")
                ]
            )
            print(f"Overall VoiceJudges Accuracy: {self.overall_score}")
            print(
                f"Issues caught: {overall['Issues Caught']}, "
                f"look-alikes dismissed: {overall['Look-alikes Dismissed']}"
            )
            print(
                f"Caller-side look-alikes dismissed: {caller_side['Score']} "
                f"({caller_side['Moments']} moments)"
            )
            print(
                f'"Yes, but it\'s fine" moments dismissed: '
                f"{yes_but_fine['Score']} ({yes_but_fine['Moments']} moments)"
            )

            return VoiceJudgesResult(
                overall_accuracy=self.overall_score,
                issues_caught=overall["Issues Caught"],
                lookalikes_dismissed=overall["Look-alikes Dismissed"],
                total_cost=float(self.predictions["Cost"].sum()),
            )

    def predict(
        self, model: DeepEvalBaseAudioDecisionModel, golden: Golden
    ) -> Dict:
        metadata = golden.additional_metadata
        try:
            answers, cost = model.decide(
                metadata["audio"],
                {EVENT_QUESTION_KEY: NoulQuestion(instructions=golden.input)},
                metadata["context"],
            )
            probability = answers.nouls[EVENT_QUESTION_KEY].probability
        except Exception as error:
            # A moment the model could not answer counts as wrong.
            return {
                "probability": None,
                "prediction": None,
                "correct": False,
                "cost": 0.0,
                "error": f"{type(error).__name__}: {error}",
            }
        prediction = "yes" if probability >= EVENT_DISMISS_BELOW else "no"
        return {
            "probability": probability,
            "prediction": prediction,
            "correct": prediction == golden.expected_output,
            "cost": float(cost or 0.0),
            "error": None,
        }

    def load_benchmark_dataset(self, task: VoiceJudgesTask) -> List[Golden]:
        from datasets import Audio, load_dataset

        if self.dataset is None:
            self.dataset = load_dataset(
                VOICE_JUDGES_DATASET, VOICE_JUDGES_CONFIG, split="test"
            )
        # Raw WAV bytes go straight to the model, so skip audio decoding.
        dataset = self.dataset.cast_column("audio", Audio(decode=False))
        dataset = dataset.filter(
            lambda row_task: row_task == task.value, input_columns=["task"]
        )

        goldens: List[Golden] = []
        for row in dataset:
            metadata = {
                key: value
                for key, value in row.items()
                if key not in ("question", "expected")
            }
            metadata["audio"] = row["audio"]["bytes"]
            goldens.append(
                Golden(
                    input=row["question"],
                    expected_output=row["expected"],
                    additional_metadata=metadata,
                )
            )
        return goldens

    def print_verbose_logs(
        self, idx: int, task_value: str, golden: Golden, result: Dict
    ) -> str:
        metadata = golden.additional_metadata
        verbose_logs = (
            f"Input:\n{golden.input}\n \n"
            f"Metric: {metadata['metric']} ({metadata['kind']}, "
            f"{metadata['channel']} channel)"
        )
        outcome = (
            f"Correct: {result['correct']}\n"
            f"Probability: {result['probability']}\n"
            f"Prediction: {result['prediction']}\n"
            f"Expected Output: {golden.expected_output}"
        )
        if result["error"]:
            outcome += f"\nError: {result['error']}"

        print("*" * 50)
        print(f"Problem {idx + 1} (Task = {task_value})")
        print("*" * 50)
        print("")
        print(verbose_logs + f"\n \n{outcome}")
        print("")
        print("=" * 70)

        return verbose_logs


def _score(predictions) -> Dict:
    def share(rows) -> Optional[float]:
        return float(rows["Correct"].mean()) if len(rows) else None

    issues = predictions["Expected Output"] == "yes"
    return {
        "Score": share(predictions),
        "Issues Caught": share(predictions[issues]),
        "Look-alikes Dismissed": share(predictions[~issues]),
        "Moments": len(predictions),
    }


def _scores(predictions, column: str):
    import pandas as pd

    return pd.DataFrame(
        [
            {column: value, **_score(rows)}
            for value, rows in predictions.groupby(column, sort=False)
        ]
    )
