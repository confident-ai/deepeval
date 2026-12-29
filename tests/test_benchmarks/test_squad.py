from unittest.mock import Mock

import pytest

from deepeval.benchmarks.squad.squad import SQuAD
from deepeval.benchmarks.squad.task import SQuADTask
from deepeval.models import DeepEvalBaseLLM


@pytest.fixture
def squad_dataset():
    datasets = pytest.importorskip("datasets")
    rows = [
        {
            "title": task.value,
            "context": context,
            "question": "Which city?",
            "answers": {"text": [city]},
        }
        for task, context, city in [
            (SQuADTask.WARSAW, "Poland's capital is Warsaw.", "Warsaw"),
            (SQuADTask.NORMANS, "Rouen is in Normandy.", "Rouen"),
        ]
    ]
    return datasets.DatasetDict(
        {"validation": datasets.Dataset.from_list(rows)}
    )


def test_loads_goldens_from_supplied_dataset(squad_dataset, monkeypatch):
    load_dataset = Mock(side_effect=AssertionError("unexpected dataset load"))
    monkeypatch.setattr("datasets.load_dataset", load_dataset)
    benchmark = SQuAD(
        dataset=squad_dataset, evaluation_model=Mock(spec=DeepEvalBaseLLM)
    )

    goldens = benchmark.load_benchmark_dataset(SQuADTask.WARSAW)

    assert [golden.expected_output for golden in goldens] == ["Warsaw"]


def test_default_dataset_is_loaded_once_across_tasks(
    squad_dataset, monkeypatch
):
    load_dataset = Mock(return_value=squad_dataset)
    monkeypatch.setattr("datasets.load_dataset", load_dataset)
    benchmark = SQuAD(evaluation_model=Mock(spec=DeepEvalBaseLLM))

    for task, answer in [
        (SQuADTask.WARSAW, "Warsaw"),
        (SQuADTask.NORMANS, "Rouen"),
    ]:
        goldens = benchmark.load_benchmark_dataset(task)
        assert [golden.expected_output for golden in goldens] == [answer]

    load_dataset.assert_called_once_with("rajpurkar/squad")
