import json

import pytest

from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from tests.test_metrics.system_one_fakes import (
    CannedLLM,
    FakeSystemOneModel,
    noul_answers,
)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("eval_mode", ["llm", "hybrid"])
@pytest.mark.parametrize("limit", [None, 1])
def test_verdict_context_when_truths_omit_dimensions(
    async_mode, eval_mode, limit
):
    context = [
        "Berkshire is a sofa.",
        '{"name": "Berkshire", "size_cm_w_d_h": "210 x 94 x 82"}',
    ]
    claim = "The Berkshire measures 210 x 94 x 82 cm."
    truths = ["The Berkshire is a sofa."]
    model = CannedLLM(
        json.dumps(
            {
                "truths": truths,
                "claims": [claim],
                "verdicts": [{"verdict": "yes"}],
            }
        )
    )
    jev = FakeSystemOneModel(answer_fn=noul_answers(0.9))
    metric = FaithfulnessMetric(
        model=model,
        system_one_model=jev if eval_mode == "hybrid" else None,
        eval_mode=eval_mode,
        async_mode=async_mode,
        include_reason=False,
        truths_extraction_limit=limit,
    )
    case = LLMTestCase(
        input="How big is the Berkshire?",
        actual_output=claim,
        retrieval_context=context,
    )

    metric.measure(case)

    expected = context if limit is None else truths
    if eval_mode == "hybrid":
        state, _ = jev.calls[0]
        assert state["retrieval_context"] == expected
    else:
        assert "\n\n".join(expected) in model.prompts[-1]
        assert (context[1] in model.prompts[-1]) == (limit is None)
