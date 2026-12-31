"""ArgumentCorrectnessMetric skips batching when there are no tool calls."""

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ArgumentCorrectnessMetric,
)
from deepeval.metrics.utils.system_one_batch import measure_system_one_batch
from deepeval.models import DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import (
    NoulAnswer,
    ScoreAnswer,
    SystemOneAnswers,
)
from deepeval.test_case import LLMTestCase


class FixedModel(DeepEvalBaseSystemOneModel):
    def load_model(self):
        return None

    def get_model_name(self):
        return "fixed"

    def decide(self, state, questions):
        answers = SystemOneAnswers()
        for name, question in questions.items():
            if hasattr(question, "levels"):
                table = {
                    i: float(i == 1) for i in range(len(question.levels))
                }
                answers.scores[name] = ScoreAnswer(
                    score=1.0, probabilities=table, confidence=1.0
                )
            else:
                answers.nouls[name] = NoulAnswer(probability=0.2)
        return answers, 0.0

    async def a_decide(self, state, questions):
        return self.decide(state, questions)


def test_argument_correctness_without_tool_calls_is_perfect_when_batched():
    model = FixedModel("fixed")
    argument = ArgumentCorrectnessMetric(
        eval_mode="system_one",
        system_one_model=model,
        async_mode=False,
    )
    relevancy = AnswerRelevancyMetric(
        eval_mode="system_one",
        system_one_model=model,
        async_mode=False,
    )
    case = LLMTestCase(input="Hi", actual_output="Hello", tools_called=[])

    handled = measure_system_one_batch(
        [argument, relevancy],
        case,
        ignore_errors=False,
        skip_on_missing_params=False,
    )
    if argument not in handled:
        argument.measure(case, _show_indicator=False)

    assert argument.score == 1.0
    assert argument.success is True
    assert argument._system_one_eval_spec(case) is None
