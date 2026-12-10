from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, ToolCall


class _StaticJudge(DeepEvalBaseLLM):
    def __init__(self):
        pass

    def load_model(self):
        return self

    def get_model_name(self):
        return "static-judge"

    def generate(self, prompt, schema=None):
        raise AssertionError("tool correctness must not call the judge")

    async def a_generate(self, prompt, schema=None):
        raise AssertionError("tool correctness must not call the judge")


def _tool_correctness(tools_called, expected_tools, use_cache):
    test_case = LLMTestCase(
        input="What's the weather in Paris?",
        actual_output="It is sunny.",
        tools_called=tools_called,
        expected_tools=expected_tools,
    )
    result = evaluate(
        [test_case],
        [ToolCorrectnessMetric(model=_StaticJudge())],
        cache_config=CacheConfig(use_cache=use_cache),
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(
            print_results=False,
            show_indicator=False,
            inspect_after_run=False,
        ),
    )
    metric_data = result.test_results[0].metrics_data[0]
    return metric_data.score, metric_data.success


def test_changed_tools_called_does_not_reuse_cached_score():
    expected = [ToolCall(name="get_weather")]
    assert _tool_correctness(
        [ToolCall(name="get_weather")], expected, use_cache=False
    ) == (1.0, True)

    assert _tool_correctness(
        [ToolCall(name="delete_account")], expected, use_cache=True
    ) == (0.0, False)


def test_changed_expected_tools_does_not_reuse_cached_score():
    called = [ToolCall(name="get_weather")]
    assert _tool_correctness(
        called, [ToolCall(name="get_weather")], use_cache=False
    ) == (1.0, True)

    assert _tool_correctness(
        called, [ToolCall(name="delete_account")], use_cache=True
    ) == (0.0, False)


def test_same_tool_calls_reuse_cached_score():
    called = [ToolCall(name="get_weather", input_parameters={"city": "Paris"})]
    expected = [ToolCall(name="get_weather")]
    assert _tool_correctness(called, expected, use_cache=False) == (1.0, True)

    metric = ToolCorrectnessMetric(model=_StaticJudge())
    metric.measure = metric.a_measure = None  # must be served from the cache
    test_case = LLMTestCase(
        input="What's the weather in Paris?",
        actual_output="It is sunny.",
        tools_called=called,
        expected_tools=expected,
    )
    result = evaluate(
        [test_case],
        [metric],
        cache_config=CacheConfig(use_cache=True),
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(
            print_results=False,
            show_indicator=False,
            inspect_after_run=False,
        ),
    )
    assert result.test_results[0].metrics_data[0].score == 1.0
