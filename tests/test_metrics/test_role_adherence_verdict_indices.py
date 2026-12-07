"""RoleAdherenceMetric scores out-of-character verdicts by turn index.

The judge returns a list of `{index, reason}` verdicts. A repeated index, or
one that does not point at an assistant turn, must not lower the score: each
assistant turn can only be out of character once.

These tests run with a stub model, so they need no LLM provider API key.
"""

import pytest

from deepeval.metrics import RoleAdherenceMetric
from deepeval.metrics.role_adherence.schema import (
    OutOfCharacterResponseVerdict,
    OutOfCharacterResponseVerdicts,
    RoleAdherenceScoreReason,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, Turn


class _StubLLM(DeepEvalBaseLLM):
    def __init__(self, verdicts):
        self._verdicts = verdicts
        super().__init__()

    def load_model(self, *args, **kwargs):
        return None

    def generate(self, prompt, schema=None, *args, **kwargs):
        if schema is OutOfCharacterResponseVerdicts:
            return OutOfCharacterResponseVerdicts(
                verdicts=[
                    OutOfCharacterResponseVerdict(**v) for v in self._verdicts
                ]
            )
        if schema is RoleAdherenceScoreReason:
            return RoleAdherenceScoreReason(reason="stub reason")
        raise AssertionError(f"unexpected schema: {schema}")

    async def a_generate(self, prompt, schema=None, *args, **kwargs):
        return self.generate(prompt, schema=schema)

    def get_model_name(self, *args, **kwargs) -> str:
        return "stub-llm"


def _test_case() -> ConversationalTestCase:
    return ConversationalTestCase(
        chatbot_role="A humble wizard",
        turns=[
            Turn(role="user", content="Hi"),
            Turn(role="assistant", content="Greetings, my magic is modest."),
            Turn(role="user", content="Show me a spell"),
            Turn(role="assistant", content="A small spark, still learning."),
            Turn(role="user", content="Something else?"),
            Turn(role="assistant", content="I am the greatest wizard ever!"),
        ],
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "verdicts",
    [
        # Same assistant turn reported twice.
        [
            {"index": 5, "reason": "arrogant"},
            {"index": 5, "reason": "arrogant again"},
        ],
        # Extra verdict on a user turn.
        [
            {"index": 5, "reason": "arrogant"},
            {"index": 4, "reason": "user turn"},
        ],
        # Extra verdict on an index past the end of the conversation.
        [
            {"index": 5, "reason": "arrogant"},
            {"index": 42, "reason": "no such turn"},
        ],
    ],
)
def test_one_out_of_character_turn_scores_two_thirds(verdicts, async_mode):
    # Pin the LLM eval mode so a local DEEPEVAL_EVAL_MODE can't swap the stub
    # judge for another model.
    metric = RoleAdherenceMetric(
        model=_StubLLM(verdicts), async_mode=async_mode, eval_mode="llm"
    )
    metric.measure(_test_case(), _show_indicator=False)

    assert metric.score == pytest.approx(2 / 3)
    assert [v.index for v in metric.out_of_character_verdicts.verdicts] == [5]
