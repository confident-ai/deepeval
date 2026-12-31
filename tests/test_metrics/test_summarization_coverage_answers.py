"""Coverage answers from the judge are read the way QAG verdicts are.

SummarizationMetric compared the judge's answer to the coverage questions with
an exact ``== "yes"``, so a judge replying "Yes." or "yes, the text states
this" was counted as a non-answer. When every answer came back that way the
coverage score was 0 and, since the metric scores ``min(alignment, coverage)``,
a perfect summary scored 0 with no error. The other QAG metrics already run
their verdicts through ``normalize_qag_verdict``.

The judge here is scripted, so no provider key is needed.
"""

import asyncio

import pytest

from deepeval.metrics import SummarizationMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

QUESTIONS = [
    "Is the Eiffel Tower in Paris?",
    "Was it completed in 1889?",
    "Is it made of iron?",
]

CASE = LLMTestCase(
    input="The Eiffel Tower is a wrought-iron tower in Paris, completed in 1889.",
    actual_output="An iron tower in Paris finished in 1889.",
)


class _ScriptedJudge(DeepEvalBaseLLM):
    def __init__(self, coverage_answer: str, summary_answer: str = None):
        self.prompts = []
        self.coverage_answer = coverage_answer
        self.summary_answer = (
            coverage_answer if summary_answer is None else summary_answer
        )
        self.answers_given = 0

    def load_model(self, *args, **kwargs):
        return self

    def get_model_name(self, *args, **kwargs):
        return "scripted-judge"

    def generate(self, prompt, schema=None, **kwargs):
        self.prompts.append(prompt)
        fields = schema.model_fields
        if schema.__name__ == "Answers":
            self.answers_given += 1
            answer = (
                self.coverage_answer
                if self.answers_given == 1
                else self.summary_answer
            )
            return schema(answers=[answer] * len(QUESTIONS))
        if "verdicts" in fields:
            return schema(verdicts=[{"verdict": "yes", "reason": "ok"}] * 3)
        if "claims" in fields:
            return schema(claims=["a", "b", "c"])
        if "truths" in fields:
            return schema(truths=["a", "b", "c"])
        return schema(reason="ok")

    async def a_generate(self, prompt, schema=None, **kwargs):
        return self.generate(prompt, schema)


@pytest.mark.parametrize(
    "answer", ["yes", "Yes", "Yes.", "yes, the text states this"]
)
def test_a_qualified_yes_still_counts_as_coverage(answer):
    metric = SummarizationMetric(
        model=_ScriptedJudge(answer),
        assessment_questions=QUESTIONS,
        async_mode=False,
        include_reason=False,
    )
    metric.measure(CASE, _show_indicator=False)

    assert metric.score_breakdown["Coverage"] == 1.0
    assert metric.score == 1.0


def test_a_no_answer_still_scores_no_coverage():
    metric = SummarizationMetric(
        model=_ScriptedJudge("yes", summary_answer="no"),
        assessment_questions=QUESTIONS,
        async_mode=False,
        include_reason=False,
    )
    metric.measure(CASE, _show_indicator=False)

    assert metric.score_breakdown["Coverage"] == 0


def _reason_prompts(judge):
    return [
        prompt
        for prompt in judge.prompts
        if "Questions the original text can answer" in prompt
    ]


def test_sync_reason_names_the_question_a_qualified_yes_answers():
    judge = _ScriptedJudge("Yes.", summary_answer="No, the summary omits this")
    metric = SummarizationMetric(
        model=judge,
        assessment_questions=QUESTIONS,
        async_mode=False,
        include_reason=True,
    )
    metric.measure(CASE, _show_indicator=False)

    prompts = _reason_prompts(judge)
    assert prompts, "the reason prompt should list the missed question"
    assert any(question in prompts[-1] for question in QUESTIONS)


def test_async_reason_names_the_question_a_qualified_yes_answers():
    judge = _ScriptedJudge("Yes.", summary_answer="No, the summary omits this")
    metric = SummarizationMetric(
        model=judge,
        assessment_questions=QUESTIONS,
        async_mode=True,
        include_reason=True,
    )
    asyncio.run(metric.a_measure(CASE, _show_indicator=False))

    prompts = _reason_prompts(judge)
    assert prompts, "the reason prompt should list the missed question"
    assert any(question in prompts[-1] for question in QUESTIONS)
