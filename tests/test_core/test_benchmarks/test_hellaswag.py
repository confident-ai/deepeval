import json
import sys
import types
from pathlib import Path

import pytest

from deepeval.benchmarks.hellaswag.hellaswag import HellaSwag
from deepeval.benchmarks.hellaswag.task import HellaSwagTask
from deepeval.benchmarks.schema import MultipleChoiceSchema

# Sorted set of `activity_label` values in the Rowan/hellaswag validation
# split (10,042 rows, 192 labels). The dataset spells some labels wrong
# ("Plataform diving", "Polishing forniture"); the loader must match them as
# they are, so a spelling fix to a task value has to fail here.
VALIDATION_LABELS = json.loads(
    (Path(__file__).parent / "hellaswag_activity_labels.json").read_text()
)


class Rows(list):
    def filter(self, predicate):
        return Rows(row for row in self if predicate(row))


def make_row(label, answer=0, copy=0):
    return {
        "activity_label": label,
        "ctx": f"Clip {copy} about {label}.",
        "endings": ["first", "second", "third", "fourth"],
        "label": str(answer),
    }


def make_benchmark(monkeypatch, labels, **kwargs):
    # Serve local rows instead of downloading Rowan/hellaswag.
    datasets = types.ModuleType("datasets")
    datasets.Dataset = Rows
    datasets.load_dataset = None  # never reached: the rows are passed in
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    rows = Rows(
        make_row(label, i % 4, i // len(set(labels)))
        for i, label in enumerate(labels)
    )
    return HellaSwag(
        dataset={"train": rows, "validation": rows}, n_shots=0, **kwargs
    )


class AnswerKeyModel:
    """Stub model that answers each question with its golden letter."""

    def __init__(self, goldens):
        self.answers = {g.input: g.expected_output for g in goldens}
        self.calls = 0

    def generate(self, prompt, schema=None):
        self.calls += 1
        # The prompt is a task header followed by the question.
        answer = next(a for q, a in self.answers.items() if prompt.endswith(q))
        return MultipleChoiceSchema(answer=answer)

    def get_model_name(self):
        return "answer-key"


def test_every_task_matches_a_validation_label(monkeypatch):
    benchmark = make_benchmark(monkeypatch, VALIDATION_LABELS)
    loaded = {}
    for task in HellaSwagTask:
        goldens = benchmark.load_benchmark_dataset(task)
        assert len(goldens) == 1, f"{task.name} matched {len(goldens)} rows"
        loaded[task] = goldens[0].input

    # Each task loads a different label, and all 192 labels are reachable.
    assert len(set(loaded.values())) == len(VALIDATION_LABELS)


@pytest.mark.parametrize("task", list(HellaSwagTask), ids=lambda t: t.name)
def test_each_task_runs_alone(monkeypatch, task):
    benchmark = make_benchmark(monkeypatch, VALIDATION_LABELS * 2, tasks=[task])
    model = AnswerKeyModel(benchmark.load_benchmark_dataset(task))

    result = benchmark.evaluate(model)

    assert model.calls == 2
    assert result.overall_accuracy == 1.0
    assert benchmark.task_scores.to_dict("records") == [
        {"Task": task.value, "Score": 1.0}
    ]


def test_no_questions_raises_clear_error(monkeypatch):
    benchmark = make_benchmark(
        monkeypatch, ["Painting"], tasks=[HellaSwagTask.SAILING]
    )

    with pytest.raises(ValueError, match="Sailing"):
        benchmark.evaluate(AnswerKeyModel([]))


def test_empty_task_in_mixed_run_warns(monkeypatch):
    benchmark = make_benchmark(
        monkeypatch,
        ["Painting"],
        tasks=[HellaSwagTask.SAILING, HellaSwagTask.PAINTING],
    )
    model = AnswerKeyModel(
        benchmark.load_benchmark_dataset(HellaSwagTask.PAINTING)
    )

    with pytest.warns(UserWarning, match="'Sailing'"):
        result = benchmark.evaluate(model)

    assert result.overall_accuracy == 1.0
