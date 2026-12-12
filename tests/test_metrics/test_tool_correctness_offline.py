from deepeval.config.settings import reset_settings
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall


def test_tool_correctness_deterministic_runs_without_openai_api_key(monkeypatch):
    """Deterministic ToolCorrectnessMetric (no available_tools/model) must not require OPENAI_API_KEY."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reset_settings(reload_dotenv=False)

    metric = ToolCorrectnessMetric(async_mode=False)
    assert metric.evaluation_model == "deterministic"

    test_case = LLMTestCase(
        input="What is the weather in Tokyo?",
        actual_output="get_weather({'city': 'Tokyo'})",
        tools_called=[ToolCall(name="get_weather", input_parameters={"city": "Tokyo"})],
        expected_tools=[ToolCall(name="get_weather", input_parameters={"city": "Tokyo"})],
    )
    score = metric.measure(test_case, _show_indicator=False)
    assert score == 1.0
    assert metric.success is True
