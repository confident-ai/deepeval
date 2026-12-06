import asyncio
import json

import pytest

from bencheval.metrics import SummarizationMetric
from bencheval.models import BenchEvalBaseLLM
from bencheval.test_case import LLMTestCase


class CoverageJudge(BenchEvalBaseLLM):
    def __init__(self, original_answers, summary_answers, structured):
        self.answer_batches = iter([original_answers, summary_answers])
        self.structured = structured
        super().__init__("coverage-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "coverage-judge"

    def generate(self, prompt, schema):
        if schema.__name__ == "Answers":
            data = {"answers": next(self.answer_batches)}
        else:
            data = {
                "Truths": {"truths": ["The sky is blue.", "Grass is green."]},
                "Claims": {"claims": ["The sky is blue."]},
                "Verdicts": {"verdicts": [{"verdict": "yes"}]},
                "SummarizationScoreReason": {"reason": "Coverage checked."},
            }[schema.__name__]
        return schema(**data) if self.structured else json.dumps(data)

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


def measure(metric, mode):
    test_case = LLMTestCase(
        input="The sky is blue. Grass is green.",
        actual_output="The sky is blue.",
    )
    if mode == "async":
        return asyncio.run(metric.a_measure(test_case, _show_indicator=False))
    return metric.measure(test_case, _show_indicator=False)


def make_metric(original_answers, summary_answers, structured, mode):
    return SummarizationMetric(
        model=CoverageJudge(original_answers, summary_answers, structured),
        eval_mode="llm",
        assessment_questions=["Is the sky blue?", "Is grass green?"],
        async_mode=mode != "sync",
    )


@pytest.mark.parametrize("mode", ["sync", "async-wrapper", "async"])
@pytest.mark.parametrize("structured", [True, False], ids=["schema", "json"])
@pytest.mark.parametrize(
    "original_count,summary_count",
    [(0, 0), (1, 1), (3, 3), (1, 2), (2, 3)],
)
def test_coverage_rejects_answer_counts_that_differ_from_questions(
    mode, structured, original_count, summary_count
):
    metric = make_metric(
        ["yes"] * original_count,
        ["yes"] * summary_count,
        structured,
        mode,
    )

    with pytest.raises(ValueError, match="Number of"):
        measure(metric, mode)


@pytest.mark.parametrize("mode", ["sync", "async-wrapper", "async"])
@pytest.mark.parametrize("structured", [True, False], ids=["schema", "json"])
@pytest.mark.parametrize(
    "summary_answers,expected_score",
    [(["yes", "yes"], 1.0), (["yes", "no"], 0.5)],
)
def test_coverage_scores_all_questions_when_answer_counts_match(
    mode, structured, summary_answers, expected_score
):
    metric = make_metric(["yes", "yes"], summary_answers, structured, mode)

    assert measure(metric, mode) == expected_score
    assert len(metric.coverage_verdicts) == 2
    assert [v.question for v in metric.coverage_verdicts] == (
        metric.assessment_questions
    )
    assert metric.reason == "Coverage checked."
    assert metric.success is True
