import asyncio
import json

import pytest

from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase, RetrievedContextData
from tests.test_metrics.system_one_fakes import CannedLLM


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "verdicts", [[], ["yes"], ["no", "yes"], ["yes", "no", "yes"]]
)
def test_contextual_precision_requires_one_verdict_per_group(
    async_mode, verdicts
):
    judge = CannedLLM(
        json.dumps(
            {
                "verdicts": [
                    {"verdict": vote, "reason": "test"} for vote in verdicts
                ]
            }
        )
    )
    metric = ContextualPrecisionMetric(
        model=judge, async_mode=async_mode, include_reason=False
    )
    test_case = LLMTestCase(
        input="When does the library open?",
        actual_output="9 a.m.",
        expected_output="9 a.m.",
        retrieval_context=[
            RetrievedContextData(source="guide", context="Hours: 9 a.m."),
            RetrievedContextData(source="guide", context="Closed on Sunday."),
            "The library accepts returns in the lobby.",
        ],
    )

    def measure():
        if async_mode:
            return asyncio.run(metric.a_measure(test_case))
        return metric.measure(test_case)

    if len(verdicts) == 2:
        assert measure() == 0.5
    else:
        with pytest.raises(
            ValueError, match=rf"Expected 2 verdicts, got {len(verdicts)}"
        ):
            measure()
