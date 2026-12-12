import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from deepeval.dataset import EvaluationDataset
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


@pytest.fixture
def callback_class(monkeypatch):
    import deepeval

    transformers = ModuleType("transformers")
    for name in (
        "TrainerCallback",
        "ProgressCallback",
        "Trainer",
        "TrainingArguments",
        "TrainerState",
        "TrainerControl",
    ):
        setattr(transformers, name, type(name, (), {}))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    directory = Path(deepeval.__file__).parent / "integrations/hugging_face"
    package_name = "_deepeval_hf_scores_test"
    package = ModuleType(package_name)
    package.__path__ = [str(directory)]
    monkeypatch.setitem(sys.modules, package_name, package)
    spec = importlib.util.spec_from_file_location(
        f"{package_name}.callback", directory / "callback.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    try:
        spec.loader.exec_module(module)
        yield module.DeepEvalHuggingFaceCallback
    finally:
        for name in list(sys.modules):
            if name.startswith(package_name + "."):
                sys.modules.pop(name, None)


class ScoreMetric(BaseMetric):
    def __init__(self, name, scores):
        self.name = name
        self.scores = scores
        self.threshold = 0.5
        self.verbose_mode = False

    def measure(self, test_case, **kwargs):
        self.score = self.scores.get(test_case.input)
        self.success = self.is_successful()
        self.reason = "Offline callback score"
        return self.score

    async def a_measure(self, test_case, **kwargs):
        return self.measure(test_case, **kwargs)

    def is_successful(self):
        return self.score is not None and self.score >= self.threshold

    @property
    def __name__(self):
        return self.name


@pytest.mark.parametrize(
    "method,quality,coverage",
    [("avg", 0.5, 0.5), ("min", 0.0, 0.25), ("max", 1.0, 0.75)],
)
@pytest.mark.parametrize(
    "inputs", [["first", "second"], ["first", "missing", "second"], ["missing"]]
)
def test_callback_aggregates_current_test_result_metric_data(
    callback_class, method, quality, coverage, inputs
):
    dataset = EvaluationDataset()
    dataset.test_cases = [
        LLMTestCase(input=value, actual_output="answer") for value in inputs
    ]
    trainer = SimpleNamespace(
        args=SimpleNamespace(num_train_epochs=1), remove_callback=Mock()
    )
    callback = callback_class(
        trainer=trainer,
        evaluation_dataset=dataset,
        metrics=[
            ScoreMetric("Quality", {"first": 0.0, "second": 1.0}),
            ScoreMetric("Coverage", {"first": 0.25, "second": 0.75}),
        ],
        aggregation_method=method,
    )

    scores = callback._calculate_metric_scores()

    assert scores == (
        {}
        if inputs == ["missing"]
        else {"Quality": quality, "Coverage": coverage}
    )


@pytest.mark.parametrize(
    "first_score,second_score",
    [(None, 1.0), (None, 0.0), (1.0, None), (0.0, None)],
)
def test_training_table_displays_missing_epoch_scores_as_blank(
    callback_class, first_score, second_score
):
    from rich.table import Table

    dataset = EvaluationDataset()
    trainer = SimpleNamespace(
        args=SimpleNamespace(num_train_epochs=2), remove_callback=Mock()
    )
    callback = callback_class(
        trainer=trainer,
        evaluation_dataset=dataset,
        metrics=[
            ScoreMetric(
                "Quality", {"epoch-1": first_score, "epoch-2": second_score}
            )
        ],
        show_table=True,
    )
    tables = []

    def create_column():
        table = Table()
        table.add_row = Mock(wraps=table.add_row)
        tables.append(table)
        return None, table

    callback.rich_manager = SimpleNamespace(
        advance_progress=Mock(),
        change_spinner_text=Mock(),
        create_column=create_column,
        update=Mock(),
    )
    state = SimpleNamespace(log_history=[])
    for epoch in (1, 2):
        dataset.test_cases = [
            LLMTestCase(input=f"epoch-{epoch}", actual_output="answer")
        ]
        state.log_history.append(
            {"epoch": epoch, "step": epoch, "loss": 0.5, "learning_rate": 0.01}
        )
        callback.on_log(None, state, None)

    table = tables[-1]
    quality_column = [column.header for column in table.columns].index(
        "Quality"
    )
    rows = table.add_row.call_args_list
    for index, score in enumerate((first_score, second_score)):
        assert rows[index].args[quality_column] == (
            "" if score is None else str(score)
        )
        history = callback.deepeval_metric_history[index]
        if score is None:
            assert "Quality" not in history
        else:
            assert history["Quality"] == score
