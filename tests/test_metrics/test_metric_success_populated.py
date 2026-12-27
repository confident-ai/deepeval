import asyncio
import json
from pathlib import Path

import pytest

from deepeval.metrics import (
    ImageCoherenceMetric,
    ImageHelpfulnessMetric,
    ImageReferenceMetric,
    ToolUseMetric,
)
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MLLMImage,
    ToolCall,
    Turn,
)
from tests.test_metrics.system_one_fakes import (
    MultimodalCannedLLM,
    ScriptedLLM,
)

CAR_IMAGE = str(Path(__file__).resolve().parent / "images" / "car.png")

IMAGE_METRIC_CLASSES = [
    ImageCoherenceMetric,
    ImageHelpfulnessMetric,
    ImageReferenceMetric,
]


class _MultimodalScriptedLLM(MultimodalCannedLLM):
    def __init__(self, replies):
        super().__init__(replies[-1], name="multimodal-scripted-llm")
        self.replies = list(replies)

    def generate(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


def _tool_use_test_case() -> ConversationalTestCase:
    return ConversationalTestCase(
        turns=[
            Turn(role="user", content="What is the weather in Tokyo?"),
            Turn(
                role="assistant",
                content="It is sunny in Tokyo.",
                tools_called=[
                    ToolCall(
                        name="get_weather",
                        input_parameters={"city": "Tokyo"},
                    )
                ],
            ),
        ]
    )


def _tool_use_replies(score: float) -> list[str]:
    return [
        json.dumps({"score": score, "reason": "tool selection evaluated"}),
        json.dumps({"score": score, "reason": "arguments evaluated"}),
        json.dumps({"reason": "final selection reason"}),
        json.dumps({"reason": "final argument reason"}),
    ]


def _image_test_case() -> LLMTestCase:
    image = MLLMImage(url=CAR_IMAGE)
    return LLMTestCase(
        input=f"Describe this car {image}",
        actual_output=f"Here is the car {image} shown above.",
    )


def _run_metric(metric, test_case, mode: str) -> None:
    if mode == "direct_async":
        asyncio.run(metric.a_measure(test_case, _show_indicator=False))
    else:
        metric.measure(test_case, _show_indicator=False)


@pytest.mark.parametrize("mode", ["sync", "async_wrapper", "direct_async"])
@pytest.mark.parametrize(
    ("score", "threshold", "strict_mode", "expected_success"),
    [
        (0.8, 0.5, False, True),
        (0.2, 0.5, False, False),
        (0.8, 0.5, True, False),
        (0.8, None, False, None),
    ],
)
def test_tool_use_metric_sets_success(
    mode, score, threshold, strict_mode, expected_success
):
    metric = ToolUseMetric(
        available_tools=[ToolCall(name="get_weather")],
        model=ScriptedLLM(_tool_use_replies(score)),
        threshold=threshold,
        strict_mode=strict_mode,
        async_mode=(mode != "sync"),
    )
    _run_metric(metric, _tool_use_test_case(), mode)

    assert metric.success is expected_success
    assert metric.success is metric.is_successful()


@pytest.mark.parametrize("mode", ["sync", "async_wrapper", "direct_async"])
def test_tool_use_metric_updates_success_across_reused_calls(mode):
    replies = _tool_use_replies(0.9) + _tool_use_replies(0.1)
    metric = ToolUseMetric(
        available_tools=[ToolCall(name="get_weather")],
        model=ScriptedLLM(replies),
        threshold=0.5,
        async_mode=(mode != "sync"),
    )
    tc = _tool_use_test_case()

    _run_metric(metric, tc, mode)
    assert metric.success is True

    _run_metric(metric, tc, mode)
    assert metric.success is False


@pytest.mark.parametrize("metric_cls", IMAGE_METRIC_CLASSES)
@pytest.mark.parametrize("mode", ["sync", "async_wrapper", "direct_async"])
@pytest.mark.parametrize(
    ("raw_score", "threshold", "strict_mode", "expected_success"),
    [
        (8.0, 0.5, False, True),
        (2.0, 0.5, False, False),
        (8.0, 0.5, True, False),
        (8.0, None, False, None),
    ],
)
def test_multimodal_image_metrics_set_success(
    metric_cls, mode, raw_score, threshold, strict_mode, expected_success
):
    reply = json.dumps({"score": raw_score, "reasoning": "evaluated"})
    metric = metric_cls(
        model=MultimodalCannedLLM(reply=reply),
        threshold=threshold,
        strict_mode=strict_mode,
        async_mode=(mode != "sync"),
    )
    _run_metric(metric, _image_test_case(), mode)

    assert metric.success is expected_success
    assert metric.success is metric.is_successful()


@pytest.mark.parametrize("metric_cls", IMAGE_METRIC_CLASSES)
@pytest.mark.parametrize("mode", ["sync", "async_wrapper", "direct_async"])
def test_multimodal_image_metrics_update_success_across_reused_calls(
    metric_cls, mode
):
    replies = [
        json.dumps({"score": 9.0, "reasoning": "coherent"}),
        json.dumps({"score": 1.0, "reasoning": "incoherent"}),
    ]
    metric = metric_cls(
        model=_MultimodalScriptedLLM(replies),
        threshold=0.5,
        async_mode=(mode != "sync"),
    )
    tc = _image_test_case()

    _run_metric(metric, tc, mode)
    assert metric.success is True

    _run_metric(metric, tc, mode)
    assert metric.success is False
