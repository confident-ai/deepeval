import json

import pytest

from deepeval.classifiers import Classifier, Label
from deepeval.classifiers.classifier.steps.decision_model import (
    a_classify_with_decision_model,
    classify_with_decision_model,
)
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import ChoiceAnswer, SystemOneAnswers
from deepeval.test_case import LLMTestCase


class _SequencedLLM(DeepEvalBaseLLM):
    def __init__(self, responses):
        self._responses = list(responses)

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        resp = self._responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        if schema is not None:
            return schema.model_validate(resp)
        return json.dumps(resp)

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return "sequenced-llm"


class _SequencedSystemOneModel(DeepEvalBaseSystemOneModel):
    def __init__(self, confidences):
        self._confidences = list(confidences)
        self.model_name = "fake-system-one"

    def load_model(self):
        return self

    def decide(self, state, questions):
        confidence = self._confidences.pop(0)
        choices = {
            key: ChoiceAnswer(
                choice="A",
                probabilities={"A": 0.9, "B": 0.1},
                confidence=confidence,
            )
            for key in questions
        }
        return SystemOneAnswers(choices=choices), None

    async def a_decide(self, state, questions):
        return self.decide(state, questions)

    def get_model_name(self) -> str:
        return "fake-system-one"


def _make_classifier(model=None, decision_model=None):
    return Classifier(
        name="routing",
        description="Route input to A or B",
        labels=[
            Label(name="A", description="Category A"),
            Label(name="B", description="Category B"),
        ],
        model=model or _SequencedLLM([]),
        decision_model=decision_model,
        eval_mode="decision_model" if decision_model else "llm",
        async_mode=False,
    )


def test_classifier_reset_usage_clears_stale_success_and_fallback_state():
    llm = _SequencedLLM(
        [
            {"label": "A", "reason": "matched A"},
            {"label": "B", "reason": "matched B"},
        ]
    )
    clf = _make_classifier(model=llm)
    tc = LLMTestCase(input="hi", actual_output="hello")

    clf.classify(tc, _show_indicator=False)
    assert clf.is_successful("A") is True
    clf.system_one_fallback_reason = "transient timeout"
    clf._system_one_outcomes = ["fallback"]

    clf.classify(tc, _show_indicator=False)

    assert clf.label == "B"
    assert clf.success is None
    assert clf.confidence is None
    assert clf.system_one_fallback_reason is None
    assert clf._system_one_outcomes is None


def test_decision_model_sync_reused_classifier_does_not_pin_confidence_to_prior_min():
    s1 = _SequencedSystemOneModel([0.25, 0.95])
    clf = _make_classifier(decision_model=s1)
    tc = LLMTestCase(input="hi", actual_output="hello")

    classify_with_decision_model([clf], tc)
    assert clf.confidence == pytest.approx(0.25)

    classify_with_decision_model([clf], tc)
    assert clf.confidence == pytest.approx(0.95)


@pytest.mark.asyncio
async def test_decision_model_async_reused_classifier_does_not_pin_confidence_to_prior_min():
    s1 = _SequencedSystemOneModel([0.2, 0.92])
    clf = _make_classifier(decision_model=s1)
    tc = LLMTestCase(input="hi", actual_output="hello")

    await a_classify_with_decision_model([clf], tc)
    assert clf.confidence == pytest.approx(0.2)

    await a_classify_with_decision_model([clf], tc)
    assert clf.confidence == pytest.approx(0.92)
