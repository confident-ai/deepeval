"""Deterministic regression tests for HallucinationMetric's treatment of context
documents that the actual output does not mention.

The judge is a stub: it emits one verdict per context item and only switches to
a third verdict when the evaluation prompt offers one. No LLM API credentials
are required.

Issue #730: an output that merely omits context facts was scored as if those
facts had been contradicted, because the prompt forced every verdict into
yes/no. A distinct "not mentioned" verdict lets the judge express omission
without accusing the output of a contradiction.
"""

import json

import pytest

from deepeval.metrics import HallucinationMetric
from deepeval.metrics.base_metric import Verdict
from deepeval.metrics.hallucination.schema import HallucinationVerdict
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

CONTEXTS = [f"Fact {i} about the topic." for i in range(10)]
THRESHOLD = 0.1


class _PromptDrivenJudge(DeepEvalBaseLLM):
    """Reports omissions as 'no' unless the prompt offers a third verdict."""

    def __init__(self, unmentioned_verdict: str = "no"):
        self.unmentioned_verdict = unmentioned_verdict
        super().__init__(model="stub-judge")

    def load_model(self, *args, **kwargs):
        return None

    def generate(self, prompt, *args, schema=None, **kwargs):
        name = schema.__name__ if schema is not None else ""
        if name == "Verdicts":
            third_offered = "borderline" in json.dumps(prompt, default=str)
            verdicts = []
            for index in range(len(CONTEXTS)):
                if index < 2:
                    verdict = "yes"
                else:
                    verdict = (
                        "borderline" if third_offered else self.unmentioned_verdict
                    )
                verdicts.append(
                    {"verdict": verdict, "reason": f"reason-{index}"}
                )
            return json.dumps({"verdicts": verdicts})
        if name == "HallucinationScoreReason":
            return json.dumps({"reason": "stub reason"})
        raise AssertionError(f"unexpected schema: {name}")

    async def a_generate(self, prompt, *args, schema=None, **kwargs):
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self, *args, **kwargs):
        return "stub-judge"


class _FixedVerdictJudge(DeepEvalBaseLLM):
    """Returns a fixed verdict sequence and records every prompt it receives."""

    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.prompts = []
        super().__init__(model="fixed-judge")

    def load_model(self, *args, **kwargs):
        return None

    def generate(self, prompt, *args, schema=None, **kwargs):
        name = schema.__name__ if schema is not None else ""
        self.prompts.append((name, prompt))
        if name == "Verdicts":
            return json.dumps(
                {
                    "verdicts": [
                        {"verdict": verdict, "reason": f"reason-{index}"}
                        for index, verdict in enumerate(self.verdicts)
                    ]
                }
            )
        if name == "HallucinationScoreReason":
            return json.dumps({"reason": "stub reason"})
        raise AssertionError(f"unexpected schema: {name}")

    async def a_generate(self, prompt, *args, schema=None, **kwargs):
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self, *args, **kwargs):
        return "fixed-judge"


def _case():
    return LLMTestCase(
        input="Summarize the topic.",
        actual_output="\n".join(CONTEXTS[:2]),
        context=list(CONTEXTS),
    )


def _metric(judge, async_mode=False, include_reason=False, threshold=THRESHOLD):
    return HallucinationMetric(
        model=judge,
        threshold=threshold,
        async_mode=async_mode,
        include_reason=include_reason,
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_unmentioned_context_is_not_penalized(async_mode):
    metric = _metric(_PromptDrivenJudge(), async_mode=async_mode)
    metric.measure(_case(), _show_indicator=False)

    assert metric.score == pytest.approx(1.0)
    assert metric.success is True
    assert len(metric.verdicts) == len(CONTEXTS)


def test_legacy_idk_verdict_is_retained_as_borderline():
    judge = _FixedVerdictJudge(["yes", "yes"] + ["idk"] * 8)
    metric = _metric(judge)
    metric.measure(_case(), _show_indicator=False)

    assert len(metric.verdicts) == len(CONTEXTS)
    assert sum(v.verdict == Verdict.BORDERLINE for v in metric.verdicts) == 8
    assert metric.score == pytest.approx(1.0)


def test_true_contradiction_still_reduces_score():
    judge = _FixedVerdictJudge(["yes"] * 9 + ["no"])
    metric = _metric(judge, threshold=0.95)
    metric.measure(_case(), _show_indicator=False)

    assert metric.score == pytest.approx(0.9)
    assert metric.success is False
    assert sum(v.verdict == Verdict.NO for v in metric.verdicts) == 1


def test_strict_mode_counts_borderline_as_pass():
    judge = _FixedVerdictJudge(["yes", "yes"] + ["borderline"] * 8)
    metric = HallucinationMetric(
        model=judge,
        threshold=1,
        strict_mode=True,
        async_mode=False,
        include_reason=False,
    )
    metric.measure(_case(), _show_indicator=False)

    assert metric.score == pytest.approx(1.0)
    assert metric.success is True
    assert len(metric.verdicts) == len(CONTEXTS)


def test_hallucination_verdict_accepts_not_mentioned():
    verdict = HallucinationVerdict(
        verdict="borderline", reason="not mentioned in the output"
    )
    assert verdict.verdict == Verdict.BORDERLINE


def test_not_mentioned_reason_is_not_reported_as_contradiction():
    judge = _FixedVerdictJudge(["no"] + ["borderline"] * 9)
    metric = _metric(judge, include_reason=True)
    metric.measure(_case(), _show_indicator=False)

    reason_prompts = [
        prompt
        for name, prompt in judge.prompts
        if name == "HallucinationScoreReason"
    ]
    assert len(reason_prompts) == 1
    assert "reason-0" in reason_prompts[0]
    assert "reason-1" not in reason_prompts[0]
