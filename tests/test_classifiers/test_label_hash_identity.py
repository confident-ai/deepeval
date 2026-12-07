import pytest

from deepeval.classifiers import Classifier, Label
from deepeval.test_case import LLMTestCase
from tests.test_classifiers.fakes import ReplyModel


@pytest.mark.parametrize("use_label_key", [False, True])
def test_classifier_result_can_lookup_its_declared_label(use_label_key):
    label = Label("pricing", "The response discusses pricing.")
    classifier = Classifier(
        name="topic",
        labels=[label],
        model=ReplyModel(),
        async_mode=False,
    )
    classifier.classify(
        LLMTestCase(input="Price?", actual_output="$20."), _show_indicator=False
    )
    key, lookup = (
        (label, classifier.label)
        if use_label_key
        else (classifier.label, label)
    )
    assert key == lookup
    assert {key: "matched"}[lookup] == "matched"
    assert len({key, lookup}) == 1


def test_description_still_distinguishes_two_label_objects():
    first = Label("pricing", "First definition")
    second = Label("pricing", "Second definition")
    assert first != second
    assert len({first, second}) == 2
    assert {first: 1}[Label("pricing", "First definition")] == 1
