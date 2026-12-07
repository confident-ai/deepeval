import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall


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
    with pytest.raises(Exception):
        ToolCorrectnessMetric(available_tools=[ToolCall(name="search")])
