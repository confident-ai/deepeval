from deepeval.config.settings import reset_settings
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, MLLMImage, ToolCall


def test_tool_correctness_deterministic_runs_without_openai_api_key(
    monkeypatch,
):
    """Deterministic ToolCorrectnessMetric (no available_tools/model) must not require OPENAI_API_KEY."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reset_settings(reload_dotenv=False)

    metric = ToolCorrectnessMetric(async_mode=False)
    assert metric.evaluation_model == "deterministic"

    test_case = LLMTestCase(
        input="What is the weather in Tokyo?",
        actual_output="get_weather({'city': 'Tokyo'})",
        tools_called=[
            ToolCall(name="get_weather", input_parameters={"city": "Tokyo"})
        ],
        expected_tools=[
            ToolCall(name="get_weather", input_parameters={"city": "Tokyo"})
        ],
    )
    score = metric.measure(test_case, _show_indicator=False)
    assert score == 1.0
    assert metric.success is True


def test_tool_correctness_deterministic_allows_multimodal_without_llm(
    monkeypatch,
):
    """Image-bearing test cases should still score deterministically when no LLM is used."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reset_settings(reload_dotenv=False)

    metric = ToolCorrectnessMetric(async_mode=False)
    img = MLLMImage(url="https://example.com/ui.png", local=False)
    test_case = LLMTestCase(
        input=f"Describe this screenshot {img} and call lookup_ui",
        actual_output="lookup_ui()",
        tools_called=[ToolCall(name="lookup_ui")],
        expected_tools=[ToolCall(name="lookup_ui")],
    )
    assert test_case.multimodal is True
    score = metric.measure(test_case, _show_indicator=False)
    assert score == 1.0
    assert metric.success is True
