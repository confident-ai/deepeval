from unittest.mock import Mock

import openai
import pytest

from deepeval.errors import ContextWindowExceededError
from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams


def _bad_request(code):
    return openai.APIError(
        "Invalid request",
        request=Mock(headers={}),
        body={"code": code},
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_judge_context_overflow_with_only_a_provider_code(wrapped):
    error = _bad_request("context_length_exceeded")
    assert "context_length_exceeded" not in str(error)
    if wrapped:
        outer = RuntimeError("Judge failed")
        outer.__cause__ = error
        error = outer

    with pytest.raises(ContextWindowExceededError) as exc:
        _measure_with_error(error)

    assert exc.value.__cause__ is error


def test_other_provider_codes_propagate_unchanged():
    error = _bad_request("invalid_model")

    with pytest.raises(openai.APIError) as exc:
        _measure_with_error(error)

    assert exc.value is error


def _measure_with_error(error):
    judge = Mock(spec=DeepEvalBaseLLM)
    judge.supports_log_probs.return_value = False
    judge.get_model_name.return_value = "offline"
    judge.generate_with_schema.side_effect = error
    metric = GEval(
        name="Quality",
        evaluation_steps=["Check the answer."],
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
        async_mode=False,
    )
    metric.measure(
        LLMTestCase(input="q", actual_output="a"), _show_indicator=False
    )
