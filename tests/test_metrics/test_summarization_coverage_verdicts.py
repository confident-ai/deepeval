"""SummarizationMetric must read coverage answers the way other QAG metrics do.

A judge that answers "Yes." or "yes, the text states this" means the same as
"yes"; the coverage score must not drop to 0 because of punctuation. Uses a
scripted judge, so it needs no API key.
"""

import pytest

from deepeval.metrics import SummarizationMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

QUESTIONS = [
    "Is the Eiffel Tower in Paris?",
    "Was it completed in 1889?",
    "Is it made of iron?",
]


def _per_question(answers):
    """One answer for every question, or a list with one answer per question."""
    if isinstance(answers, str):
        return [answers] * len(QUESTIONS)
    assert len(answers) == len(QUESTIONS)
    return list(answers)


class ScriptedJudge(DeepEvalBaseLLM):
    """Answers the coverage questions with fixed strings."""

    def __init__(self, original_answers, summary_answers):
        self.answers = [
            _per_question(original_answers),
            _per_question(summary_answers),
        ]
        self.reason_prompts = []

    def load_model(self):
        return self

    def get_model_name(self):
        return "scripted-judge"

    def generate(self, prompt, schema=None, **kwargs):
        fields = schema.model_fields if schema else {}
        if schema is not None and schema.__name__ == "Answers":
            # First call answers from the original text, second from the summary.
            return schema(answers=self.answers.pop(0))
        if "verdicts" in fields:
            return schema(verdicts=[{"verdict": "yes", "reason": "ok"}] * 3)
        if "claims" in fields:
            return schema(claims=["a", "b", "c"])
        if "truths" in fields:
            return schema(truths=["a", "b", "c"])
        if "reason" in fields:
            self.reason_prompts.append(prompt)
            return schema(reason="ok")
        raise AssertionError(f"unexpected schema: {schema}")

    async def a_generate(self, prompt, schema=None, **kwargs):
        return self.generate(prompt, schema)


def _measure(original_answer, summary_answer, async_mode=False):
    judge = ScriptedJudge(original_answer, summary_answer)
    metric = SummarizationMetric(
        model=judge,
        assessment_questions=QUESTIONS,
        async_mode=async_mode,
    )
    metric.measure(
        LLMTestCase(
            input="The Eiffel Tower is a wrought-iron tower in Paris, completed in 1889.",
            actual_output="An iron tower in Paris finished in 1889.",
        ),
        _show_indicator=False,
    )
    return metric, judge


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "answer", ["yes", "Yes", "Yes.", " YES ", "yes, the text states this"]
)
def test_spelled_out_yes_counts_as_covered(answer, async_mode):
    metric, _ = _measure(answer, answer, async_mode)
    assert metric.score_breakdown["Coverage"] == 1.0
    assert metric.score == 1.0


@pytest.mark.parametrize("async_mode", [False, True])
def test_summary_answered_no_is_not_covered(async_mode):
    metric, _ = _measure("Yes.", "No.", async_mode)
    assert metric.score_breakdown["Coverage"] == 0.0


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("no_answer", ["No.", "No, it does not say."])
def test_reason_lists_questions_the_summary_missed(no_answer, async_mode):
    _, judge = _measure("Yes.", no_answer, async_mode)
    reason_prompt = judge.reason_prompts[-1]
    for question in QUESTIONS:
        assert question in reason_prompt


@pytest.mark.parametrize("async_mode", [False, True])
def test_mixed_answers_give_the_covered_fraction(async_mode):
    metric, _ = _measure("Yes.", ["Yes.", "No.", "no"], async_mode)
    assert metric.score_breakdown["Coverage"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("async_mode", [False, True])
def test_original_no_is_left_out_of_the_denominator(async_mode):
    # Only the two questions the original answers "yes" count; one is covered.
    metric, _ = _measure(
        ["Yes.", "No.", "Yes."], ["Yes.", "Yes.", "No."], async_mode
    )
    assert metric.score_breakdown["Coverage"] == pytest.approx(1 / 2)


@pytest.mark.parametrize("async_mode", [False, True])
def test_reason_lists_only_the_missed_questions(async_mode):
    _, judge = _measure("Yes.", ["Yes.", "No.", "Yes, it is."], async_mode)
    reason_prompt = judge.reason_prompts[-1]
    assert QUESTIONS[1] in reason_prompt
    assert QUESTIONS[0] not in reason_prompt
    assert QUESTIONS[2] not in reason_prompt


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("answer", ["Not mentioned", "N/A", "idk", "Unknown"])
def test_non_yes_no_summary_answer_is_missed_in_score_and_reason(
    answer, async_mode
):
    # The score already treats these as not covered; the reason must agree.
    metric, judge = _measure("Yes.", answer, async_mode)
    assert metric.score_breakdown["Coverage"] == 0.0
    reason_prompt = judge.reason_prompts[-1]
    for question in QUESTIONS:
        assert question in reason_prompt
