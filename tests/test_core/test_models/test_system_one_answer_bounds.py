import pytest
from pydantic import ValidationError

from deepeval.models.system_one.schema import (
    ChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
    SystemOneAnswers,
)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
@pytest.mark.parametrize("kind", ["noul", "choice", "score"])
def test_invalid_probabilities_cannot_enter_decisions(value, kind):
    with pytest.raises(ValidationError):
        if kind == "noul":
            NoulAnswer(probability=value)
        elif kind == "choice":
            ChoiceAnswer(
                choice="yes", probabilities={"yes": value}, confidence=1
            )
        else:
            ScoreAnswer(score=1, probabilities={1: value}, confidence=1)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_confidence_cannot_bypass_confidence_gate(value):
    with pytest.raises(ValidationError):
        SystemOneAnswers.model_validate(
            {
                "choices": {
                    "q": {
                        "choice": "yes",
                        "probabilities": {"yes": 1},
                        "confidence": value,
                    }
                }
            }
        )


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scores_are_rejected(score):
    with pytest.raises(ValidationError):
        ScoreAnswer(score=score, probabilities={0: 0.0, 1: 1.0}, confidence=1)


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_probability_endpoints_and_undecided_answers_remain_valid(probability):
    answer = NoulAnswer(probability=probability)
    assert answer.probability == probability
    assert answer.confidence == abs(2 * probability - 1)
