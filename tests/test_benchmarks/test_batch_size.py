from unittest.mock import Mock

import pytest

from deepeval.benchmarks import DROP, MMLU
from deepeval.benchmarks.drop.task import DROPTask
from deepeval.benchmarks.tasks import MMLUTask
from deepeval.benchmarks.utils import should_use_batch
from deepeval.dataset import Golden
from deepeval.models import DeepEvalBaseLLM


class BatchJudge(DeepEvalBaseLLM):
    def __init__(self, answer="A"):
        self.answer = answer
        self.single_calls = 0
        self.batch_sizes = []
        super().__init__("batch-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "batch-judge"

    def generate(self, prompt, schema):
        self.single_calls += 1
        return schema(answer=self.answer)

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)

    def batch_generate(self, prompts, schemas):
        self.batch_sizes.append(len(prompts))
        return [schema(answer=self.answer) for schema in schemas]


class IndexSize:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


@pytest.mark.parametrize(
    "batch_size,expected", [(None, False), (0, False), (1, True), (3, True)]
)
def test_should_use_batch_size(batch_size, expected):
    assert should_use_batch(BatchJudge(), batch_size) is expected


@pytest.mark.parametrize("batch_size", [-1, -5])
def test_should_use_batch_rejects_negative_size(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        should_use_batch(BatchJudge(), batch_size)


@pytest.mark.parametrize("batch_size", [True, False, 1.5, 0.0, "2"])
def test_should_use_batch_rejects_noninteger_size(batch_size):
    with pytest.raises(TypeError, match="batch_size"):
        should_use_batch(BatchJudge(), batch_size)


@pytest.mark.parametrize(
    "batch_size,expected", [(IndexSize(0), False), (IndexSize(2), True)]
)
def test_should_use_batch_accepts_integer_index_protocol(batch_size, expected):
    assert should_use_batch(BatchJudge(), batch_size) is expected


@pytest.fixture(params=["mmlu", "drop"])
def benchmark_and_model(request, monkeypatch):
    if request.param == "mmlu":
        benchmark = MMLU(tasks=[MMLUTask.ASTRONOMY], n_shots=0)
        answer = "A"
        context = None
    else:
        benchmark = DROP(tasks=[list(DROPTask)[0]], n_shots=0)
        answer = "2"
        context = ["number"]
    benchmark.shots_dataset = [{}]
    goldens = [
        Golden(
            input=f"Question {i}",
            expected_output=answer,
            context=context,
            multimodal=False,
        )
        for i in range(3)
    ]
    load_dataset = Mock(return_value=goldens)
    monkeypatch.setattr(benchmark, "load_benchmark_dataset", load_dataset)
    return benchmark, BatchJudge(answer), load_dataset


@pytest.mark.parametrize("batch_size", [None, 0, 1, 2])
def test_evaluate_scores_every_question(benchmark_and_model, batch_size):
    benchmark, model, load_dataset = benchmark_and_model

    result = benchmark.evaluate(model, batch_size=batch_size)

    assert result.overall_accuracy == 1.0
    assert benchmark.overall_score == 1.0
    assert len(benchmark.predictions) == 3
    assert benchmark.predictions["Correct"].tolist() == [1, 1, 1]
    load_dataset.assert_called_once()
    if batch_size is None or batch_size == 0:
        assert model.single_calls == 3
        assert model.batch_sizes == []
    else:
        assert model.single_calls == 0
        assert model.batch_sizes == ([1, 1, 1] if batch_size == 1 else [2, 1])


@pytest.mark.parametrize("batch_size", [-1, -5])
def test_evaluate_rejects_negative_size_before_loading_data(
    benchmark_and_model, batch_size
):
    benchmark, model, load_dataset = benchmark_and_model

    with pytest.raises(ValueError, match="batch_size"):
        benchmark.evaluate(model, batch_size=batch_size)

    load_dataset.assert_not_called()
    assert model.single_calls == 0
    assert model.batch_sizes == []
