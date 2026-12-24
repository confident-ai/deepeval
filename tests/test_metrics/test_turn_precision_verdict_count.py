from unittest.mock import patch

import pytest

from deepeval.metrics import TurnContextualPrecisionMetric
from deepeval.metrics.turn_contextual_precision.schema import (
    ContextualPrecisionVerdict,
)
from deepeval.test_case import ConversationalTestCase, Turn
from tests.test_core.stubs import DummyModel


def _measure(contexts, answers, async_mode):
    case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="What was revenue?"),
            Turn(role="assistant", content="42", retrieval_context=contexts),
        ],
        expected_outcome="Report revenue.",
    )
    with patch(
        "deepeval.metrics.turn_contextual_precision.turn_contextual_precision.initialize_model",
        return_value=(DummyModel(), True),
    ):
        metric = TurnContextualPrecisionMetric(
            async_mode=async_mode, include_reason=False, eval_mode="llm"
        )
    verdicts = [
        ContextualPrecisionVerdict(verdict=answer, reason="test")
        for answer in answers
    ]
    hook = "_a_generate_verdicts" if async_mode else "_generate_verdicts"
    with patch.object(metric, hook, return_value=verdicts):
        return metric.measure(case, _show_indicator=False)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("answers", [[], ["yes"], ["yes", "no", "yes"]])
def test_incomplete_or_extra_ranked_verdicts_raise(answers, async_mode):
    with pytest.raises(ValueError, match="2 verdicts"):
        _measure(["expenses", "revenue"], answers, async_mode)


@pytest.mark.parametrize("async_mode", [False, True])
def test_ranked_verdicts_and_empty_context_keep_their_scores(async_mode):
    assert _measure(["expenses", "revenue"], ["no", "yes"], async_mode) == 0.5
    assert _measure([], [], async_mode) == 1.0
