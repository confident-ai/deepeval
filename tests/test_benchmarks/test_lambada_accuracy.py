import pytest

from deepeval.benchmarks.lambada.lambada import LAMBADA
from deepeval.models import DeepEvalBaseLLM


class AnswerModel(DeepEvalBaseLLM):
    """Return scripted answers without any provider calls."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = 0
        super().__init__(model="lambada-offline")

    def load_model(self):
        return self

    def get_model_name(self):
        return "lambada-offline"

    def generate(self, prompt, schema=None):
        self.calls += 1
        return schema(answer=next(self.answers))

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.mark.parametrize(
    ("rows", "answers", "limit", "expected_scores", "expected_accuracy"),
    [
        (["blue", "red"], ["blue", "red"], 5, [1, 1], 1.0),
        (["blue", "red"], ["blue", "green"], 5, [1, 0], 0.5),
        (["blue", "red"], ["blue", "green"], 2, [1, 0], 0.5),
        (["blue", "red"], ["blue"], 1, [1], 1.0),
        (["blue"], ["green"], 3, [0], 0.0),
        ([], [], 3, [], 0.0),
    ],
)
def test_lambada_accuracy_uses_evaluated_rows(
    rows, answers, limit, expected_scores, expected_accuracy
):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("pandas")
    dataset = datasets.DatasetDict(
        {
            "test": datasets.Dataset.from_dict(
                {
                    "text": [
                        f"The lights changed. They turned {word}"
                        for word in rows
                    ]
                }
            )
        }
    )
    benchmark = LAMBADA(n_shots=0, n_problems=limit, dataset=dataset)
    model = AnswerModel(answers)

    result = benchmark.evaluate(model)

    assert model.calls == len(expected_scores)
    assert benchmark.predictions["Correct"].tolist() == expected_scores
    assert benchmark.overall_score == pytest.approx(expected_accuracy)
    assert result.overall_accuracy == pytest.approx(expected_accuracy)
