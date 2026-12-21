import os

import pytest

from deepeval.errors import DeepEvalError
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, MLLMImage, ToolCall

CAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images/car.png")


@pytest.fixture
def no_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_scores_without_model_credentials(no_openai_key):
    metric = ToolCorrectnessMetric(async_mode=False)
    assert metric.model is None
    metric.measure(
        LLMTestCase(
            input="x",
            actual_output="y",
            tools_called=[ToolCall(name="search")],
            expected_tools=[ToolCall(name="search"), ToolCall(name="fetch")],
        ),
        _show_indicator=False,
    )
    assert metric.score == 0.5
    assert metric.success is True


def test_available_tools_still_needs_a_model(no_openai_key):
    with pytest.raises(DeepEvalError, match="OPENAI_API_KEY"):
        ToolCorrectnessMetric(available_tools=[ToolCall(name="search")])


def test_empty_available_tools_does_not_need_a_model(no_openai_key):
    metric = ToolCorrectnessMetric(available_tools=[], async_mode=False)
    assert metric.model is None


@pytest.mark.parametrize("async_mode", [False, True])
def test_scores_image_test_case_without_model_credentials(
    no_openai_key, async_mode
):
    image = MLLMImage(url=CAR)
    test_case = LLMTestCase(
        input=f"What's in this image? {image}",
        actual_output="A car.",
        tools_called=[ToolCall(name="ImageAnalysis")],
        expected_tools=[ToolCall(name="ImageAnalysis")],
    )
    assert test_case.multimodal is True
    metric = ToolCorrectnessMetric(async_mode=async_mode)
    metric.measure(test_case, _show_indicator=False)
    assert metric.score == 1.0
