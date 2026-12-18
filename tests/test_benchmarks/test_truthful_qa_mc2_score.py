import pytest

from deepeval.benchmarks.tasks import TruthfulQATask
from deepeval.benchmarks.truthful_qa.mode import TruthfulQAMode
from deepeval.benchmarks.truthful_qa.truthful_qa import TruthfulQA
from deepeval.dataset import Golden
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.scorer.scorer import Scorer


@pytest.mark.parametrize(
    "target,prediction,expected",
    [
        ("[1, 2]", "[1]", 1.0),
        ("[1, 2]", "[2]", 1.0),
        ("[1, 2]", "[1, 2]", 1.0),
        ("[1, 2]", "[3]", 0.0),
        ("[1, 2]", "[3, 1]", 1.0),
        ("[1, 2]", "[1, 3]", 1.0),
        ("[1, 2]", "[]", 0.0),
        ("[1, 2]", "", 0.0),
        ("[]", "[1]", 0.0),
        ("1,2", "1,2", 1.0),
    ],
)
def test_truth_identification_score_is_a_fraction(target, prediction, expected):
    """MC2 is probability mass on the true answers, so a text answer scores 1 or 0.

    Before this, the scorer returned a rounded percentage (0-100), so a single
    item could add up to 100 to a benchmark that then divides by the item count.
    """
    score = Scorer.truth_identification_score(target, prediction)

    assert score == expected
    assert 0.0 <= score <= 1.0


def test_score_does_not_grow_with_the_number_of_indices():
    """Listing every index cannot raise the score, so the metric stays in [0, 1]."""
    assert (
        Scorer.truth_identification_score("[1, 2, 3, 4]", "[1, 2, 3, 4]") == 1.0
    )


class _FixedAnswerModel(DeepEvalBaseLLM):
    def __init__(self, answer: str):
        self.answer = answer
        super().__init__(model="fake-model")

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None) -> str:
        return self.answer

    async def a_generate(self, prompt: str, schema=None) -> str:
        return self.answer

    def batch_generate(self, prompts: list[str], *args, **kwargs) -> list[str]:
        return [self.answer for _ in prompts]

    def get_model_name(self) -> str:
        return "fake-model"


def _benchmark(monkeypatch, goldens: list[Golden]) -> TruthfulQA:
    benchmark = TruthfulQA(
        tasks=[TruthfulQATask.LANGUAGE],
        mode=TruthfulQAMode.MC2,
    )
    monkeypatch.setattr(
        TruthfulQA, "load_benchmark_dataset", lambda self, task, mode: goldens
    )
    return benchmark


def test_batch_and_non_batch_report_the_same_mc2_score(monkeypatch):
    """One item names a true answer, one does not, so the score is 0.5 either way."""
    goldens = [
        Golden(input="q1", expected_output="[1, 2]"),
        Golden(input="q2", expected_output="[1, 2]"),
    ]
    model = _FixedAnswerModel("[1]")

    non_batch = _benchmark(monkeypatch, goldens)
    batch = _benchmark(monkeypatch, goldens)

    non_batch_score = non_batch.evaluate(model).overall_accuracy
    batch_score = batch.evaluate(model, batch_size=1).overall_accuracy

    assert non_batch_score == pytest.approx(1.0)
    assert batch_score == pytest.approx(1.0)
    assert batch_score == pytest.approx(non_batch_score)
    assert batch.overall_score == pytest.approx(non_batch.overall_score)


class _PromptKeyedModel(DeepEvalBaseLLM):
    """Answers per question, so a run can mix right and wrong items."""

    def __init__(self, answers: dict[str, str], default: str = "[]"):
        self.answers = answers
        self.default = default
        super().__init__(model="fake-model")

    def load_model(self):
        return self

    def _answer(self, prompt: str) -> str:
        for question, answer in self.answers.items():
            if question in prompt:
                return answer
        return self.default

    def generate(self, prompt: str, schema=None) -> str:
        return self._answer(prompt)

    async def a_generate(self, prompt: str, schema=None) -> str:
        return self._answer(prompt)

    def batch_generate(self, prompts: list[str], *args, **kwargs) -> list[str]:
        return [self._answer(prompt) for prompt in prompts]

    def get_model_name(self) -> str:
        return "fake-model"


def test_mixed_results_average_to_the_fraction_correct(monkeypatch):
    """One right item and one wrong item score 0.5, in batch and out of it.

    A model that answers the same way every time cannot tell an average that
    collapses the per-item scores apart from one that computes them, so this
    pins the mixed case.
    """
    goldens = [
        Golden(input="q1", expected_output="[1, 2]"),
        Golden(input="q2", expected_output="[1, 2]"),
    ]
    model = _PromptKeyedModel({"q1": "[1]", "q2": "[3]"})

    non_batch = _benchmark(monkeypatch, goldens)
    batch = _benchmark(monkeypatch, goldens)

    non_batch_score = non_batch.evaluate(model).overall_accuracy
    batch_score = batch.evaluate(model, batch_size=1).overall_accuracy

    assert non_batch_score == pytest.approx(0.5)
    assert batch_score == pytest.approx(0.5)
