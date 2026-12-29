from unittest.mock import Mock

import pytest

from deepeval.classifiers import Classifier, Label
from deepeval.models import DeepEvalBaseLLM


@pytest.mark.parametrize("labels", ["refund", "billing", "NONE"])
def test_classifier_rejects_bare_string_labels(labels):
    with pytest.raises(TypeError, match="sequence.*single string"):
        Classifier(
            name="Intent",
            labels=labels,
            model=Mock(spec=DeepEvalBaseLLM),
            eval_mode="llm",
        )


@pytest.mark.parametrize(
    "labels, expected",
    [
        (["refund"], ["refund"]),
        (("refund", Label(name="billing")), ["refund", "billing"]),
    ],
)
def test_classifier_keeps_whole_labels(labels, expected):
    classifier = Classifier(
        name="Intent",
        labels=labels,
        model=Mock(spec=DeepEvalBaseLLM),
        eval_mode="llm",
    )

    assert [label.name for label in classifier.labels] == expected
