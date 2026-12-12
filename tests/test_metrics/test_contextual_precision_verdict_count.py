import asyncio
import json
import re

import pytest

from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase, MLLMImage, RetrievedContextData
from tests.test_metrics.system_one_fakes import CannedLLM, MultimodalCannedLLM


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


@pytest.mark.parametrize("async_mode", [False, True])
def test_contextual_precision_keeps_text_and_image_in_one_node(async_mode):
    image = MLLMImage(url="https://example.com/library.png")

    class LabelCountingJudge(MultimodalCannedLLM):
        def generate(self, prompt, *args, **kwargs):
            nodes = re.findall(r"Node (\d+):", str(prompt))
            assert str(image) in str(prompt)
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "verdict": "no" if n == "1" else "yes",
                            "reason": "test",
                        }
                        for n in nodes
                    ]
                }
            )

    test_case = LLMTestCase(
        input="When does the library open?",
        actual_output="9 a.m.",
        expected_output="9 a.m.",
        retrieval_context=[f"Library entrance {image}", "Hours: 9 a.m."],
    )
    metric = ContextualPrecisionMetric(
        model=LabelCountingJudge(), async_mode=async_mode, include_reason=False
    )

    assert metric.measure(test_case) == 0.5
