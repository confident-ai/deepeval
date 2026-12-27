import json

import pytest

from deepeval.benchmarks import ResearchRubrics
from deepeval.models import DeepEvalBaseLLM


class ScriptedModel(DeepEvalBaseLLM):
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def load_model(self):
        return self

    def get_model_name(self):
        return "scripted"

    def generate(self, prompt, schema=None):
        self.calls.append(prompt)
        output = next(self.outputs)
        if schema and isinstance(output, tuple):
            return schema(verdict=output[0]), output[1]
        return output

    async def a_generate(self, *args, **kwargs):
        return self.generate(*args, **kwargs)


def sample(name, *weights):
    return {
        "sample_id": name,
        "domain": "Science",
        "prompt": f"Research {name}",
        "rubrics": [
            {"criterion": f"Check {i}", "axis": "Evidence", "weight": w}
            for i, w in enumerate(weights)
        ],
    }


def test_weighted_scores_are_averaged_per_prompt():
    judge = ScriptedModel(
        ("partial", 0), '{"verdict":"yes"}', '{"verdict":"yes"}'
    )
    benchmark = ResearchRubrics(
        judge=judge, dataset=[sample("a", 4, -3), sample("b", 10)]
    )
    result = benchmark.evaluate(ScriptedModel(("report A", 0), "report B"))
    assert benchmark.predictions["Score"].tolist() == [-0.25, 1.0]
    assert result.overall_accuracy == benchmark.overall_score == 0.375
    assert benchmark.task_scores["Score"].tolist() == [0.375]
    assert benchmark.axis_scores == {"Evidence": 0.375}
    assert benchmark.priority_scores == {True: 0.75, False: -0.375}
    assert benchmark.criterion_scores["Mandatory"].tolist() == [
        True,
        False,
        True,
    ]
    assert benchmark.criterion_scores["Contribution"].tolist() == [
        0.5,
        -0.75,
        1,
    ]
    assert json.loads(judge.calls[0].split("\n", 1)[1])["report"] == "report A"


def test_binary_subset_limits_calls():
    judge = ScriptedModel('{"verdict":"no"}')
    benchmark = ResearchRubrics(
        judge=judge,
        grading="binary",
        n_problems=1,
        dataset=[sample("a", 1), sample("b", 1)],
    )
    assert benchmark.evaluate(ScriptedModel("report")).overall_accuracy == 0
    assert len(judge.calls) == 1


def test_binary_rejects_partial_credit():
    benchmark = ResearchRubrics(
        judge=ScriptedModel('{"verdict":"partial"}'),
        grading="binary",
        dataset=[sample("a", 1)],
    )
    with pytest.raises(ValueError, match="verdict"):
        benchmark.evaluate(ScriptedModel("report"))


@pytest.mark.parametrize("dataset", [[], [sample("a", -1, 0)]])
def test_unscorable_dataset_fails_before_generation(dataset):
    benchmark = ResearchRubrics(judge=ScriptedModel(), dataset=dataset)
    with pytest.raises(ValueError):
        benchmark.evaluate(ScriptedModel())


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_subset(limit):
    with pytest.raises(ValueError, match="n_problems"):
        ResearchRubrics(judge=ScriptedModel(), n_problems=limit)
