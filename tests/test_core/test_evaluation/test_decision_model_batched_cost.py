import pytest

from deepeval.classifiers import Classifier, Label
from deepeval.classifiers.classifier.steps.decision_model import (
    a_classify_with_decision_model,
    classify_with_decision_model,
)
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import ChoiceAnswer, SystemOneAnswers
from deepeval.models.utils import EvaluationCost
from deepeval.test_case import LLMTestCase


class _UnusedLLM(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        raise AssertionError("LLM fallback should not be invoked")

    async def a_generate(self, prompt: str, schema=None):
        raise AssertionError("LLM fallback should not be invoked")

    def get_model_name(self) -> str:
        return "unused-llm"


class _CostSystemOneModel(DeepEvalBaseSystemOneModel):
    def __init__(self, cost):
        self._cost = cost
        self.model_name = "cost-system-one"

    def load_model(self):
        return self

    def decide(self, state, questions):
        choices = {
            key: ChoiceAnswer(
                choice="A",
                probabilities={"A": 0.9, "B": 0.1},
                confidence=0.9,
            )
            for key in questions
        }
        return SystemOneAnswers(choices=choices), self._cost

    async def a_decide(self, state, questions):
        return self.decide(state, questions)

    def get_model_name(self) -> str:
        return "cost-system-one"


def _make_classifiers(model, count: int):
    classifiers = []
    for i in range(count):
        clf = Classifier(
            name=f"clf_{i}",
            description=f"Classifier {i}",
            labels=[
                Label(name="A", description="Option A"),
                Label(name="B", description="Option B"),
            ],
            model=_UnusedLLM(),
            decision_model=model,
            eval_mode="decision_model",
            async_mode=False,
        )
        clf.using_native_model = True
        classifiers.append(clf)
    return classifiers


def test_batched_decision_model_preserves_tokens_and_cost():
    cost = EvaluationCost(0.03, input_tokens=101, output_tokens=20)
    s1 = _CostSystemOneModel(cost)
    classifiers = _make_classifiers(s1, count=2)
    tc = LLMTestCase(input="hi", actual_output="hello")

    classify_with_decision_model(classifiers, tc)

    assert sum(c.input_tokens for c in classifiers) == 101
    assert sum(c.output_tokens for c in classifiers) == 20
    assert all(c.input_tokens > 0 and c.output_tokens > 0 for c in classifiers)
    assert sum(c.evaluation_cost for c in classifiers) == pytest.approx(0.03)


@pytest.mark.asyncio
async def test_batched_decision_model_async_preserves_unknown_cost_as_none():
    cost = EvaluationCost(None, input_tokens=100, output_tokens=20)
    s1 = _CostSystemOneModel(cost)
    classifiers = _make_classifiers(s1, count=2)
    tc = LLMTestCase(input="hi", actual_output="hello")

    await a_classify_with_decision_model(classifiers, tc)

    assert all(c.evaluation_cost is None for c in classifiers)
    assert [c.input_tokens for c in classifiers] == [50, 50]
    assert [c.output_tokens for c in classifiers] == [10, 10]


def test_single_classifier_and_none_cost_behavior_preserved():
    cost = EvaluationCost(0.02, input_tokens=40, output_tokens=10)
    [single] = _make_classifiers(_CostSystemOneModel(cost), count=1)
    tc = LLMTestCase(input="hi", actual_output="hello")

    classify_with_decision_model([single], tc)
    assert single.evaluation_cost == pytest.approx(0.02)
    assert single.input_tokens == 40
    assert single.output_tokens == 10

    pair = _make_classifiers(_CostSystemOneModel(None), count=2)
    classify_with_decision_model(pair, tc)
    assert all(c.evaluation_cost is None for c in pair)
