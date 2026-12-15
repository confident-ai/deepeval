import pytest

from deepeval.errors import DeepEvalError
from deepeval.metrics import JevEval
from deepeval.metrics.jev_eval import Choice
from deepeval.models.system_one.schema import ChoiceAnswer, SystemOneAnswers
from deepeval.test_case import LLMTestCase, SingleTurnParams
from tests.test_metrics.system_one_fakes import FakeSystemOneModel


def metric_for(probabilities):
    return JevEval(
        name="Grounding",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        questions=[
            Choice(
                "Is the answer grounded?",
                options={"yes": 1, "no": 0, "na": None},
            )
        ],
        system_one_model=FakeSystemOneModel(
            SystemOneAnswers(
                choices={
                    "q_0": ChoiceAnswer(
                        choice="yes", probabilities=probabilities, confidence=1
                    )
                }
            )
        ),
        include_reason=False,
        async_mode=False,
    )


@pytest.mark.parametrize(
    "probabilities",
    [
        {},
        {"unrelated": 1},
        {"yes": 0, "no": 0},
        {"na": 0.3},
        {"yes": 0.1, "unrelated": 0.9},
    ],
)
def test_invalid_choice_distribution_cannot_produce_a_passing_metric(
    probabilities,
):
    with pytest.raises(DeepEvalError, match="q_0"):
        metric_for(probabilities).measure(
            LLMTestCase(input="question", actual_output="answer")
        )


@pytest.mark.parametrize(
    "probabilities, expected",
    [({"na": 1}, 1), ({"yes": 0.25, "no": 0.75}, 0.25)],
)
def test_known_and_not_applicable_choices_still_score(probabilities, expected):
    assert (
        metric_for(probabilities).measure(
            LLMTestCase(input="question", actual_output="answer")
        )
        == expected
    )
