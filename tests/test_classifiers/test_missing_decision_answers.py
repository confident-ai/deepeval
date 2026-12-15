import pytest

from deepeval.classifiers import Classifier, IssueClassifier, Label
from deepeval.errors import DeepEvalError
from deepeval.models.system_one.schema import (
    ChoiceAnswer,
    NoulAnswer,
    SystemOneAnswers,
)
from deepeval.test_case import LLMTestCase
from tests.test_metrics.system_one_fakes import FakeSystemOneModel

CASE = LLMTestCase(
    input="Where is my order?", actual_output="It is on its way."
)
LABELS = [Label("Wrong answer"), Label("Missing answer")]


def make_classifier(model, async_mode, multi_label):
    options = dict(
        name="reply",
        labels=LABELS,
        decision_model=model,
        eval_mode="decision_model",
        async_mode=async_mode,
    )
    if multi_label:
        return IssueClassifier(evidence_config=None, **options)
    return Classifier(allow_none=True, **options)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "multi_label,answers,missing",
    [
        (False, SystemOneAnswers(), "0"),
        (
            False,
            SystemOneAnswers(nouls={"0": NoulAnswer(probability=0.1)}),
            "0",
        ),
        (
            True,
            SystemOneAnswers(nouls={"0#0": NoulAnswer(probability=0.1)}),
            "0#1",
        ),
        (
            True,
            SystemOneAnswers(nouls={"0#0": NoulAnswer(probability=0.9)}),
            "0#1",
        ),
    ],
    ids=[
        "missing-choice",
        "wrong-kind",
        "missing-negative",
        "missing-positive",
    ],
)
def test_missing_answers_do_not_become_successful_classifications(
    async_mode, multi_label, answers, missing
):
    model = FakeSystemOneModel(answers, cost=0.001)
    classifier = make_classifier(model, async_mode, multi_label)

    with pytest.raises(DeepEvalError, match="missing.*answer") as error:
        classifier.classify(CASE, _show_indicator=False)

    assert missing in str(error.value)
    assert classifier.name in str(error.value)
    assert classifier.error == str(error.value)
    assert classifier.is_successful([]) is False
    assert classifier.classifications == []
    assert classifier.evaluation_cost == 0.001


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("multi_label", [False, True])
def test_complete_negative_answers_still_allow_no_label(
    async_mode, multi_label
):
    answers = (
        SystemOneAnswers(
            nouls={
                "0#0": NoulAnswer(probability=0.1),
                "0#1": NoulAnswer(probability=0.1),
            }
        )
        if multi_label
        else SystemOneAnswers(
            choices={
                "0": ChoiceAnswer(
                    choice="NONE", probabilities={"NONE": 1.0}, confidence=1.0
                )
            }
        )
    )
    classifier = make_classifier(
        FakeSystemOneModel(answers), async_mode, multi_label
    )

    assert classifier.classify(CASE, _show_indicator=False) is None
    assert classifier.error is None
    assert classifier.is_successful([]) is True
