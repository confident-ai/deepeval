from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.models.utils import EvaluationCost
from deepeval.test_case import LLMTestCase, SingleTurnParams


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "cost, usage, expected",
    [
        (None, (12, 5), (12, 5)),
        (0.25, (8, 0), (8, 0)),
        (None, (3, None), (3, None)),
        (None, None, (None, None)),
        (EvaluationCost(0.25, 10, 4), (10, 4), (10, 4)),
    ],
)
def test_geval_records_raw_judge_usage_once(async_mode, cost, usage, expected):
    judge = Mock(spec=DeepEvalBaseLLM)
    judge.get_model_name.return_value = "offline"
    judge.supports_log_probs.return_value = True
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"score": 8, "reason": "ok"}')
            )
        ],
        usage=(
            SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
            if usage
            else None
        ),
    )
    judge.generate_raw_response.return_value = (response, cost)
    judge.a_generate_raw_response.return_value = (response, cost)
    metric = GEval(
        name="Quality",
        evaluation_steps=["Check the answer."],
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
        async_mode=async_mode,
    )

    metric.measure(
        LLMTestCase(input="q", actual_output="a"), _show_indicator=False
    )

    assert metric.score == pytest.approx(0.8)
    assert (metric.input_tokens, metric.output_tokens) == expected
    if cost is None:
        assert metric.evaluation_cost is None
