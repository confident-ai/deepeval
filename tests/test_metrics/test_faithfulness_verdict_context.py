"""Offline regression tests for FaithfulnessMetric verdict context (#4126).

When ``truths_extraction_limit`` is unset (``None``), ``FaithfulnessMetric``
previously judged extracted claims only against ``self.truths``. If truth
extraction dropped granular attributes (such as dimensions or IDs) from
structured ``retrieval_context`` entries, accurate claims were rated
``borderline`` and penalized to ``0.0`` when ``penalize_ambiguous_claims=True``.
"""

import json

import pytest

from deepeval.metrics import FaithfulnessMetric
from deepeval.metrics.base_metric import Verdict
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, MLLMImage
from deepeval.test_case.llm_test_case import RetrievedContextData
from tests.test_metrics.system_one_fakes import (
    FakeSystemOneModel,
    MultimodalCannedLLM,
    noul_answers,
)

PRODUCT_RECORD = json.dumps(
    {
        "product_id": "B07B4M6CN1",
        "name": "Rivet Berkshire Mid-Century Modern Sofa",
        "price_inr": 17199,
        "size_cm_w_d_h": "210 x 94 x 82",
    }
)
MISSING_DETAIL = "210 x 94 x 82"
SUMMARY_TRUTH = (
    "The Rivet Berkshire Mid-Century Modern Sofa (B07B4M6CN1) costs 17199 INR."
)


def _extract_verdict_retrieval_context(prompt: str) -> str:
    _, after_header = prompt.split("Retrieval Contexts:\n", 1)
    context_section, _ = after_header.split("\n\nClaims:", 1)
    return context_section


class _DetailCheckingJudge(DeepEvalBaseLLM):
    """Deterministic stub judge simulating detail loss during truth extraction."""

    def __init__(self):
        self.prompts: list[str] = []
        super().__init__("detail-checking-stub")

    def load_model(self):
        return self

    def get_model_name(self):
        return "detail-checking-stub"

    def generate(self, prompt: str, schema=None) -> tuple[str, float]:
        self.prompts.append(prompt)
        if '"truths"' in prompt:
            # Simulates an extraction LLM summarizing a record without sizes.
            reply = {"truths": [SUMMARY_TRUTH]}
        elif '"claims"' in prompt:
            reply = {
                "claims": [
                    f"The Rivet Berkshire Mid-Century Modern Sofa measures {MISSING_DETAIL} cm."
                ]
            }
        elif '"verdicts"' in prompt:
            verdict_context = _extract_verdict_retrieval_context(prompt)
            if MISSING_DETAIL in verdict_context:
                reply = {"verdicts": [{"verdict": "yes"}]}
            else:
                reply = {
                    "verdicts": [
                        {
                            "verdict": "borderline",
                            "reason": "Dimensions not mentioned in context.",
                        }
                    ]
                }
        else:
            reply = {"reason": "All claims checked against context."}
        if schema is not None:
            return schema.model_validate(reply), 0.0
        return json.dumps(reply), 0.0

    async def a_generate(
        self, prompt: str, schema=None
    ) -> tuple[str, float] | tuple[object, float]:
        return self.generate(prompt, schema=schema)


def _product_test_case(
    retrieval_context: list[str | RetrievedContextData] | None = None,
) -> LLMTestCase:
    return LLMTestCase(
        input="What are the dimensions of the Rivet sofa?",
        actual_output=f"The Rivet Berkshire Mid-Century Modern Sofa measures {MISSING_DETAIL} cm.",
        retrieval_context=(
            [PRODUCT_RECORD] if retrieval_context is None else retrieval_context
        ),
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_faithfulness_judges_against_retrieval_context_when_limit_is_none(
    async_mode: bool,
):
    judge = _DetailCheckingJudge()
    metric = FaithfulnessMetric(
        model=judge,
        eval_mode="llm",
        async_mode=async_mode,
        penalize_ambiguous_claims=True,
        strict_mode=True,
    )

    score = metric.measure(_product_test_case())

    verdict_context = _extract_verdict_retrieval_context(judge.prompts[2])
    assert MISSING_DETAIL in verdict_context
    assert score == 1.0
    assert metric.verdicts[0].verdict == Verdict.YES
    assert metric.truths == [SUMMARY_TRUTH]


@pytest.mark.parametrize("async_mode", [False, True])
def test_faithfulness_uses_truths_when_truths_extraction_limit_is_set(
    async_mode: bool,
):
    judge = _DetailCheckingJudge()
    metric = FaithfulnessMetric(
        model=judge,
        eval_mode="llm",
        async_mode=async_mode,
        truths_extraction_limit=1,
        penalize_ambiguous_claims=True,
    )

    score = metric.measure(_product_test_case())

    verdict_context = _extract_verdict_retrieval_context(judge.prompts[2])
    assert verdict_context == SUMMARY_TRUTH
    assert MISSING_DETAIL not in verdict_context
    assert metric.verdicts[0].verdict == Verdict.BORDERLINE
    assert score == 0.0


@pytest.mark.parametrize("async_mode", [False, True])
def test_faithfulness_passes_serialized_retrieved_context_data_to_verdicts(
    async_mode: bool,
):
    judge = _DetailCheckingJudge()
    metric = FaithfulnessMetric(
        model=judge,
        eval_mode="llm",
        async_mode=async_mode,
        penalize_ambiguous_claims=True,
    )

    score = metric.measure(
        _product_test_case(
            retrieval_context=[
                RetrievedContextData(context=PRODUCT_RECORD, source="catalog")
            ]
        )
    )

    verdict_context = _extract_verdict_retrieval_context(judge.prompts[2])
    assert verdict_context == f"catalog: {PRODUCT_RECORD}"
    assert score == 1.0


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("limit,expect_raw_context", [(None, True), (1, False)])
def test_faithfulness_hybrid_mode_uses_matching_verdict_context(
    async_mode: bool, limit: int | None, expect_raw_context: bool
):
    judge = _DetailCheckingJudge()
    jev = FakeSystemOneModel(answer_fn=noul_answers(0.9))
    metric = FaithfulnessMetric(
        model=judge,
        system_one_model=jev,
        eval_mode="hybrid",
        async_mode=async_mode,
        truths_extraction_limit=limit,
    )

    metric.measure(_product_test_case())

    state, _ = jev.calls[0]
    expected = [PRODUCT_RECORD] if expect_raw_context else [SUMMARY_TRUTH]
    assert state["retrieval_context"] == expected


def test_faithfulness_direct_generate_verdicts_falls_back_to_truths():
    judge = _DetailCheckingJudge()
    metric = FaithfulnessMetric(model=judge, eval_mode="llm", async_mode=False)
    metric.claims = [f"The sofa measures {MISSING_DETAIL} cm."]
    metric.truths = [f"Sofa dimensions: {MISSING_DETAIL}."]

    verdicts = metric._generate_verdicts(multimodal=False)

    assert len(verdicts) == 1
    assert verdicts[0].verdict == Verdict.YES


@pytest.mark.parametrize("async_mode", [False, True])
def test_faithfulness_multimodal_passes_retrieval_context_to_verdicts(
    async_mode: bool,
):
    image = MLLMImage(url="https://example.com/sofa.png")
    canned_reply = json.dumps(
        {
            "truths": [SUMMARY_TRUTH],
            "claims": [f"The sofa measures {MISSING_DETAIL} cm."],
            "verdicts": [{"verdict": "yes"}],
            "reason": "ok",
        }
    )
    llm = MultimodalCannedLLM(canned_reply)
    metric = FaithfulnessMetric(
        model=llm,
        eval_mode="llm",
        async_mode=async_mode,
        penalize_ambiguous_claims=True,
    )

    score = metric.measure(
        LLMTestCase(
            input="What are the sofa dimensions?",
            actual_output=f"The sofa measures {MISSING_DETAIL} cm.",
            retrieval_context=[f"{PRODUCT_RECORD} {image}"],
        )
    )

    verdict_context = _extract_verdict_retrieval_context(llm.prompts[2])
    assert MISSING_DETAIL in verdict_context
    assert score == 1.0


@pytest.mark.parametrize("async_mode", [False, True])
def test_faithfulness_hybrid_multimodal_routes_verdicts_to_llm(
    async_mode: bool,
):
    image = MLLMImage(url="https://example.com/mug.png")
    canned_reply = json.dumps(
        {
            "truths": ["The image shows a red coffee mug."],
            "claims": ["The mug in the image is red."],
            "verdicts": [{"verdict": "yes"}],
            "reason": "Supported by the image.",
        }
    )
    llm = MultimodalCannedLLM(canned_reply)
    # System One returns P(yes)=0.0 if called; hybrid multimodal verdicts must
    # route to the image-capable LLM instead of sending unresolved markers.
    jev = FakeSystemOneModel(answer_fn=noul_answers(0.0))
    metric = FaithfulnessMetric(
        model=llm,
        system_one_model=jev,
        eval_mode="hybrid",
        async_mode=async_mode,
    )

    score = metric.measure(
        LLMTestCase(
            input="What color is the mug?",
            actual_output="The mug in the image is red.",
            retrieval_context=[f"{image}"],
        )
    )

    assert jev.calls == []
    assert len(llm.prompts) == 4
    verdict_context = _extract_verdict_retrieval_context(llm.prompts[2])
    assert "DEEPEVAL:IMAGE" in verdict_context
    assert metric.verdicts[0].verdict == Verdict.YES
    assert score == 1.0
