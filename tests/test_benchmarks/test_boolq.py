import pytest

from deepeval.benchmarks.bool_q.bool_q import BoolQ
from deepeval.dataset import Golden
from deepeval.scorer import Scorer


class AlwaysYes:
    def generate(self, prompt, schema):
        return schema(answer="Yes")


@pytest.mark.parametrize(
    "answers, limit, expected_accuracy",
    [
        (["Yes", "No"], 3270, 0.5),
        (["Yes", "No"], 2, 0.5),
        (["Yes", "No"], 1, 1.0),
        ([], 2, 0.0),
    ],
)
def test_boolq_accuracy_uses_evaluated_rows(
    monkeypatch, answers, limit, expected_accuracy
):
    benchmark = BoolQ.__new__(BoolQ)
    benchmark.n_problems = limit
    benchmark.n_shots = 0
    benchmark.verbose_mode = False
    benchmark.scorer = Scorer()
    goldens = [Golden(input="Q?", expected_output=a) for a in answers]
    monkeypatch.setattr(benchmark, "load_benchmark_dataset", lambda: goldens)

    result = benchmark.evaluate(AlwaysYes())

    assert (
        result.overall_accuracy == benchmark.overall_score == expected_accuracy
    )
    assert len(benchmark.predictions) == len(answers[:limit])
