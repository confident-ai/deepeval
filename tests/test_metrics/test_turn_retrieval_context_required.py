"""Turn RAG metrics require retrieval_context on at least one turn."""

import pytest

from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import (
    TurnContextualPrecisionMetric,
    TurnContextualRecallMetric,
    TurnContextualRelevancyMetric,
    TurnFaithfulnessMetric,
)
from deepeval.test_case import ConversationalTestCase, Turn
from tests.test_metrics.system_one_fakes import CannedLLM

MISSING_CONTEXT = ConversationalTestCase(
    turns=[
        Turn(role="user", content="What is the refund window?"),
        Turn(role="assistant", content="You have 30 days."),
    ],
    expected_outcome="The assistant states the 30-day refund window.",
)


@pytest.mark.parametrize(
    "metric_cls",
    [
        TurnFaithfulnessMetric,
        TurnContextualRelevancyMetric,
        TurnContextualRecallMetric,
        TurnContextualPrecisionMetric,
    ],
)
def test_turn_rag_metrics_reject_conversations_without_retrieval_context(
    metric_cls,
):
    metric = metric_cls(model=CannedLLM(), async_mode=False)
    with pytest.raises(MissingTestCaseParamsError, match="retrieval_context"):
        metric.measure(MISSING_CONTEXT, _show_indicator=False)
    assert "retrieval_context" in metric.error


USER_ONLY_CONTEXT = ConversationalTestCase(
    turns=[
        Turn(
            role="user",
            content="What is the refund window?",
            retrieval_context=["Refunds take 30 days."],
        ),
        Turn(role="assistant", content="You have 30 days."),
    ],
    expected_outcome="The assistant states the 30-day refund window.",
)


@pytest.mark.parametrize(
    "metric_cls",
    [
        TurnFaithfulnessMetric,
        TurnContextualRelevancyMetric,
        TurnContextualRecallMetric,
        TurnContextualPrecisionMetric,
    ],
)
def test_turn_rag_metrics_reject_retrieval_context_only_on_user_turn(
    metric_cls,
):
    metric = metric_cls(model=CannedLLM(), async_mode=False)
    with pytest.raises(MissingTestCaseParamsError, match="retrieval_context"):
        metric.measure(USER_ONLY_CONTEXT, _show_indicator=False)
    assert "retrieval_context" in metric.error
