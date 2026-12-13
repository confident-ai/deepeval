from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall
from deepeval.test_run.cache import _add_tool_calls_to_cache_dict
from deepeval.utils import serialize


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


def _cache_key(tools_called, expected_tools=None):
    test_case = LLMTestCase(
        input="What's the weather in Paris?",
        actual_output="It is sunny.",
        tools_called=tools_called,
        expected_tools=expected_tools,
    )
    cache_dict = {
        SingleTurnParams.INPUT.value: test_case.input,
        SingleTurnParams.ACTUAL_OUTPUT.value: test_case.actual_output,
        SingleTurnParams.EXPECTED_OUTPUT.value: test_case.expected_output,
        SingleTurnParams.CONTEXT.value: test_case.context,
        SingleTurnParams.RETRIEVAL_CONTEXT.value: test_case.retrieval_context,
        "hyperparameters": None,
    }
    _add_tool_calls_to_cache_dict(cache_dict, test_case)
    return serialize(cache_dict)


def _tool_correctness(tools_called, expected_tools, use_cache, **metric_kwargs):
    test_case = LLMTestCase(
        input="What's the weather in Paris?",
        actual_output="It is sunny.",
        tools_called=tools_called,
        expected_tools=expected_tools,
    )
    result = evaluate(
        [test_case],
        [ToolCorrectnessMetric(model=_StaticJudge(), **metric_kwargs)],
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


def test_reordered_tool_calls_produce_different_cache_keys():
    # serialize() sorts lists, so tools must be stored as a JSON string or
    # [A, B] and [B, A] collide and ToolCorrectnessMetric(ordering=True) can
    # return a stale cached score.
    a = ToolCall(name="get_weather")
    b = ToolCall(name="get_forecast")
    expected = [a, b]

    assert _cache_key([a, b], expected) != _cache_key([b, a], expected)
    assert _cache_key([a, b], expected) == _cache_key([a, b], expected)
    assert _cache_key([a, b], [a, b]) != _cache_key([a, b], [b, a])

    assert (
        _tool_correctness(
            [a, b], expected, use_cache=False, should_consider_ordering=True
        )[0]
        == 1.0
    )
    # Must miss the cache and score 0.5, not reuse the prior 1.0.
    assert (
        _tool_correctness(
            [b, a], expected, use_cache=True, should_consider_ordering=True
        )[0]
        == 0.5
    )
