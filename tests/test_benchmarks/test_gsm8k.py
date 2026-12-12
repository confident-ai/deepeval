"""GSM8K scoring for reference answers written with thousands separators."""

import pytest

from deepeval.benchmarks import GSM8K
from deepeval.benchmarks.schema import NumberSchema
from deepeval.models import DeepEvalBaseLLM

_TRAIN = [
    {"question": f"Train question {i}?", "answer": f"Work {i}.\n#### {i}"}
    for i in range(3)
]
_TEST = [
    {"question": "How many apples?", "answer": "Lots.\n#### 1,600"},
    {"question": "How many pears?", "answer": "Many.\n#### 1,450,000"},
    {"question": "How many plums?", "answer": "Few.\n#### 42"},
]
_ANSWERS = {
    "How many apples?": 1600,
    "How many pears?": 1450000,
    "How many plums?": 42,
}


def _answer_for(prompt: str) -> int:
    for question, answer in _ANSWERS.items():
        if question in prompt:
            return answer
    raise AssertionError("unexpected prompt")


class _SchemaModel(DeepEvalBaseLLM):
    """Always answers correctly through the NumberSchema path."""

    def __init__(self):
        self.model = None

    def load_model(self):
        return None

    def generate(self, prompt: str, schema=None):
        assert schema is NumberSchema
        return NumberSchema(answer=_answer_for(prompt))

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return "schema-model"


class _TextModel(_SchemaModel):
    """No schema support: answers correctly as free text with separators."""

    def generate(self, prompt: str, schema=None):
        if schema is not None:
            raise TypeError("schema not supported")
        return f"{_answer_for(prompt):,}"

    def get_model_name(self):
        return "text-model"


@pytest.mark.parametrize("model_cls", [_SchemaModel, _TextModel])
def test_correct_answers_with_thousands_separators_score_1(model_cls):
    benchmark = GSM8K(n_shots=3, n_problems=len(_TEST))
    benchmark.dataset = {"train": _TRAIN, "test": _TEST}

    result = benchmark.evaluate(model=model_cls())

    assert list(benchmark.predictions["Correct"]) == [1, 1, 1]
    assert result.overall_accuracy == 1.0
