"""TurnFaithfulnessMetric scores each assistant turn once per window.

Windows are cumulative, so a window that re-extracts claims from every earlier
assistant turn counts turn 1's claims in up to `window_size` windows. The score
then depends on where an unsupported claim sits in the conversation instead of
being the mean of the per-turn scores.

The stub judge below runs offline: a claim `Cn` is supported only when a
retrieved document in the window reads `fact Cn`.
"""

import re

import pytest

from deepeval.metrics import TurnFaithfulnessMetric
from deepeval.metrics.turn_faithfulness.schema import Claims, Truths, Verdicts
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, Turn

CLAIM = re.compile(r"\bC\d+\b")


class _FactJudge(DeepEvalBaseLLM):
    def __init__(self):
        super().__init__(model="fact-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "fact-judge"

    def generate(self, prompt: str, schema=None):
        if schema is Truths:
            context = prompt.rsplit("REFERENCE CONTEXT:", 1)[1]
            return Truths(truths=[f"fact {c}" for c in CLAIM.findall(context)])
        if schema is Claims:
            output = prompt.rsplit("ASSISTANT OUTPUT:", 1)[1]
            return Claims(claims=CLAIM.findall(output))
        if schema is Verdicts:
            context, claims = prompt.rsplit("CLAIMS:", 1)
            supported = set(CLAIM.findall(context.rsplit("REFERENCE", 1)[1]))
            return Verdicts(
                verdicts=[
                    {"verdict": "yes" if c in supported else "no"}
                    for c in CLAIM.findall(claims)
                ]
            )
        raise AssertionError(f"unexpected schema {schema}")

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)


def _conversation(answers, documents):
    turns = []
    for i, (answer, document) in enumerate(zip(answers, documents)):
        turns.append(Turn(role="user", content=f"question {i}"))
        turns.append(
            Turn(
                role="assistant",
                content=answer,
                retrieval_context=[document] if document else None,
            )
        )
    return ConversationalTestCase(turns=turns)


def _measure(test_case, async_mode, window_size=10):
    metric = TurnFaithfulnessMetric(
        model=_FactJudge(),
        eval_mode="llm",
        async_mode=async_mode,
        include_reason=False,
        window_size=window_size,
    )
    metric.measure(test_case, _show_indicator=False)
    return metric.score


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("window_size", [1, 10])
@pytest.mark.parametrize("unsupported_turn", [0, 3])
def test_score_does_not_depend_on_which_turn_is_unsupported(
    async_mode, window_size, unsupported_turn
):
    answers = ["C1", "C2", "C3", "C4"]
    documents = ["fact C1", "fact C2", "fact C3", "fact C4"]
    documents[unsupported_turn] = "fact C0"

    score = _measure(_conversation(answers, documents), async_mode, window_size)

    assert score == pytest.approx(0.75)


@pytest.mark.parametrize("async_mode", [False, True])
def test_claims_can_be_supported_by_an_earlier_turns_context(async_mode):
    test_case = _conversation(["C1", "C2"], ["fact C1 fact C2", None])

    assert _measure(test_case, async_mode) == pytest.approx(1.0)


@pytest.mark.parametrize("async_mode", [False, True])
def test_every_reply_of_the_last_interaction_is_scored(async_mode):
    test_case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="question 0"),
            Turn(role="assistant", content="C1", retrieval_context=["fact C1"]),
            Turn(role="user", content="question 1"),
            Turn(role="assistant", content="C2", retrieval_context=["fact C2"]),
            Turn(role="assistant", content="C3"),
        ]
    )

    assert _measure(test_case, async_mode) == pytest.approx(0.75)
