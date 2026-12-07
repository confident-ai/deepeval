import pytest
from pydantic import ValidationError

from deepeval.metrics.jev_eval import Choice, Noul, Score
from deepeval.metrics.jev_eval.utils import aggregate, outcomes_from_answers
from deepeval.models.system_one.schema import NoulAnswer, SystemOneAnswers


@pytest.mark.parametrize("weight", [1e308, 5e-324])
def test_weighted_score_is_invariant_to_weight_scale(weight):
    questions = [Noul("a", weight=weight), Noul("b", weight=weight)]
    answers = SystemOneAnswers(
        nouls={
            "q_0": NoulAnswer(probability=0.25),
            "q_1": NoulAnswer(probability=0.75),
        }
    )
    assert aggregate(
        outcomes_from_answers(questions, answers)
    ) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "question",
    [
        {"cls": Noul, "statement": "a"},
        {"cls": Score, "question": "a", "levels": ["bad", "good"]},
        {"cls": Choice, "question": "a", "options": {"bad": 0, "good": 1}},
    ],
)
def test_infinite_weight_is_rejected(question):
    fields = dict(question)
    cls = fields.pop("cls")
    with pytest.raises(ValidationError, match="finite"):
        cls(weight=float("inf"), **fields)
