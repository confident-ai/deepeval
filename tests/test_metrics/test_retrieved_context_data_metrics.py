"""Regression tests: metrics must accept ``RetrievedContextData`` items in
``retrieval_context``.

``LLMTestCase.retrieval_context`` and ``Turn.retrieval_context`` are typed
``List[Union[str, RetrievedContextData]]``, but FaithfulnessMetric,
ContextualRelevancyMetric, TurnFaithfulnessMetric and
TurnContextualRelevancyMetric joined or split the items as plain strings and
crashed with ``TypeError`` before calling the judge. In multimodal mode,
ContextualRecallMetric, TurnContextualRecallMetric and
TurnContextualPrecisionMetric crashed the same way while numbering the nodes.
In text mode, ContextualRecallMetric sent the judge the items' ``repr``.
These run offline with a canned judge.
"""

import json

import pytest

from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    TurnContextualPrecisionMetric,
    TurnContextualRecallMetric,
    TurnContextualRelevancyMetric,
    TurnFaithfulnessMetric,
)
from deepeval.metrics.retrieval_context_display import (
    retrieval_context_to_strings,
)
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MLLMImage,
    Turn,
)
from deepeval.test_case.llm_test_case import RetrievedContextData
from tests.test_metrics.system_one_fakes import (
    CannedLLM,
    FakeSystemOneModel,
    MultimodalCannedLLM,
    noul_answers,
)

FACT = "Paris is the capital of France."
RENDERED = f"wiki: {FACT}"
IMAGE = MLLMImage(url="https://example.com/map.png")

# One reply that satisfies every schema these metrics parse along the way.
CANNED_REPLY = json.dumps(
    {
        "truths": [FACT],
        "claims": ["Paris is the capital of France."],
        "verdicts": [{"verdict": "yes", "reason": "ok", "statement": FACT}],
        "reason": "ok",
    }
)


def _structured_context():
    return [RetrievedContextData(context=FACT, source="wiki")]


def test_retrieval_context_to_strings_uses_the_type_serializer():
    mixed = ["plain chunk", RetrievedContextData(context=FACT, source="wiki")]

    assert retrieval_context_to_strings(mixed) == ["plain chunk", RENDERED]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "metric_cls",
    [FaithfulnessMetric, ContextualRelevancyMetric, ContextualRecallMetric],
)
def test_single_turn_metrics_accept_retrieved_context_data(
    metric_cls, async_mode
):
    llm = CannedLLM(CANNED_REPLY)
    metric = metric_cls(model=llm, eval_mode="llm", async_mode=async_mode)

    metric.measure(
        LLMTestCase(
            input="What is the capital of France?",
            actual_output="Paris is the capital of France.",
            expected_output="Paris is the capital of France.",
            retrieval_context=_structured_context(),
        )
    )

    assert metric.score == 1.0
    assert any(RENDERED in str(p) for p in llm.prompts)


@pytest.mark.parametrize("async_mode", [False, True])
def test_hybrid_contextual_recall_renders_retrieved_context_data(async_mode):
    jev = FakeSystemOneModel(answer_fn=noul_answers(0.9))
    metric = ContextualRecallMetric(
        model=CannedLLM(CANNED_REPLY),
        system_one_model=jev,
        eval_mode="hybrid",
        async_mode=async_mode,
    )

    metric.measure(
        LLMTestCase(
            input="What is the capital of France?",
            actual_output="Paris.",
            expected_output="Paris is the capital of France.",
            retrieval_context=_structured_context(),
        )
    )

    state, _ = jev.calls[0]
    assert state["retrieval_context"] == [RENDERED]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "metric_class", [TurnFaithfulnessMetric, TurnContextualRelevancyMetric]
)
def test_turn_metrics_accept_retrieved_context_data(metric_class, async_mode):
    llm = CannedLLM(CANNED_REPLY)
    metric = metric_class(model=llm, eval_mode="llm", async_mode=async_mode)

    metric.measure(
        ConversationalTestCase(
            turns=[
                Turn(role="user", content="What is the capital of France?"),
                Turn(
                    role="assistant",
                    content="Paris is the capital of France.",
                    retrieval_context=_structured_context(),
                ),
            ]
        )
    )

    assert metric.score == 1.0
    assert any(RENDERED in str(p) for p in llm.prompts)


@pytest.mark.parametrize("async_mode", [False, True])
def test_multimodal_contextual_recall_accepts_retrieved_context_data(
    async_mode,
):
    llm = MultimodalCannedLLM(CANNED_REPLY)
    metric = ContextualRecallMetric(
        model=llm, eval_mode="llm", async_mode=async_mode
    )
    test_case = LLMTestCase(
        input=f"What is the capital of France? {IMAGE}",
        actual_output="Paris.",
        expected_output="Paris is the capital of France.",
        retrieval_context=_structured_context(),
    )
    assert test_case.multimodal

    metric.measure(test_case)

    assert metric.score == 1.0
    assert any(RENDERED in str(p) for p in llm.prompts)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "metric_cls", [TurnContextualRecallMetric, TurnContextualPrecisionMetric]
)
def test_turn_multimodal_metrics_accept_retrieved_context_data(
    metric_cls, async_mode
):
    llm = MultimodalCannedLLM(CANNED_REPLY)
    metric = metric_cls(model=llm, eval_mode="llm", async_mode=async_mode)
    test_case = ConversationalTestCase(
        turns=[
            Turn(
                role="user", content=f"What is the capital of France? {IMAGE}"
            ),
            Turn(
                role="assistant",
                content="Paris.",
                retrieval_context=_structured_context(),
            ),
        ],
        expected_outcome="Paris is the capital of France.",
    )
    assert test_case.multimodal

    metric.measure(test_case)

    assert metric.score == 1.0
    assert any(RENDERED in str(p) for p in llm.prompts)
