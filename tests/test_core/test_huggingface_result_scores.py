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
