"""Tests for AnswerRelevancyMetric empty actual_output validation.

These tests verify that AnswerRelevancyMetric raises MissingTestCaseParamsError
when actual_output is missing/empty:
  - None (missing param)
  - "" (empty string)
  - whitespace-only strings (normalized to empty by LLMTestCase)

These tests use DummyModel and do not require OPENAI_API_KEY.
"""

import pytest
from unittest.mock import patch
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.metrics.utils import check_llm_test_case_params
from deepeval.test_case import LLMTestCase
from deepeval.errors import MissingTestCaseParamsError
from tests.test_core.stubs import DummyModel


def make_metric(*, async_mode: bool = False) -> AnswerRelevancyMetric:
    """Create AnswerRelevancyMetric with DummyModel so no LLM calls are made."""
    with patch(
        "deepeval.metrics.answer_relevancy.answer_relevancy.initialize_model"
    ) as mock_init:
        mock_init.return_value = (DummyModel(), True)
        return AnswerRelevancyMetric(
            async_mode=async_mode,
        )


def test_answer_relevancy_none_actual_output_raises_sync():
    metric = make_metric(async_mode=False)
    tc = LLMTestCase(input="hi", actual_output=None)

    with pytest.raises(MissingTestCaseParamsError) as exc_info:
        metric.measure(tc, _show_indicator=False)

    msg = str(exc_info.value).lower()
    assert "actual_output" in msg


def test_answer_relevancy_empty_actual_output_raises_sync():
    """Empty string actual_output should raise MissingTestCaseParamsError (sync)."""
    metric = make_metric(async_mode=False)
    tc = LLMTestCase(input="What if these shoes don't fit?", actual_output="")

    with pytest.raises(MissingTestCaseParamsError) as exc_info:
        metric.measure(tc, _show_indicator=False)

    msg = str(exc_info.value).lower()
    assert "cannot be empty" in msg or "actual_output" in msg


def test_answer_relevancy_whitespace_actual_output_raises_validation():
    """Whitespace-only actual_output normalizes to empty and is rejected."""
    metric = make_metric(async_mode=False)
    tc = LLMTestCase(
        input="What if these shoes don't fit?", actual_output="   "
    )

    # Only validate inputs here. Running the full metric would require a real
    # model that supports generate_with_schema.
    assert tc.actual_output == ""
    with pytest.raises(
        MissingTestCaseParamsError, match="actual_output.*cannot be empty"
    ):
        check_llm_test_case_params(
            test_case=tc,
            test_case_params=metric._required_params,
            input_image_count=None,
            actual_output_image_count=None,
            metric=metric,
            model=metric.model,
            multimodal=tc.multimodal,
        )
