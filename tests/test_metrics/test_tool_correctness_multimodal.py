import json

import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.models.llms.multimodal import multimodal_parts
from deepeval.test_case import LLMTestCase, MLLMImage, ToolCall
from tests.test_metrics.system_one_fakes import (
    FakeSystemOneModel,
    answer_everything,
)


class _StubMultimodalJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        score: float = 0.25,
        reason: str = "A better tool was available",
        *,
        multimodal_supported: bool = True,
    ):
        self._score = score
        self._reason = reason
        self._multimodal_supported = multimodal_supported
        self.sync_calls = 0
        self.async_calls = 0
        self.prompts = []
        super().__init__("stub-multimodal-judge")

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return "stub-multimodal-judge"

    def supports_multimodal(self) -> bool:
        return self._multimodal_supported

    def generate(self, prompt: str, schema=None):
        self.sync_calls += 1
        self.prompts.append(prompt)
        return json.dumps({"score": self._score, "reason": self._reason})

    async def a_generate(self, prompt: str, schema=None):
        self.async_calls += 1
        self.prompts.append(prompt)
        return json.dumps({"score": self._score, "reason": self._reason})


def _available_tools():
    return [
        ToolCall(
            name="WebSearch",
            description="Search the web using text queries.",
        ),
        ToolCall(
            name="ImageAnalysis",
            description="Inspect and describe an image.",
        ),
    ]


def _multimodal_test_case(
    *,
    tools_called=None,
    expected_tools=None,
):
    image = MLLMImage(url="https://example.com/cat.png")
    return (
        LLMTestCase(
            input=f"Describe the cat {image}",
            actual_output="A cat",
            tools_called=tools_called or [ToolCall(name="WebSearch")],
            expected_tools=expected_tools or [ToolCall(name="WebSearch")],
        ),
        image,
    )


def _text_test_case():
    return LLMTestCase(
        input="Describe the cat",
        actual_output="A cat",
        tools_called=[ToolCall(name="WebSearch")],
        expected_tools=[ToolCall(name="WebSearch")],
    )


def test_sync_measure_multimodal_with_available_tools_scores_tool_selection():
    judge = _StubMultimodalJudge(
        score=0.25,
        reason="ImageAnalysis should have been chosen over WebSearch.",
    )
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        eval_mode="llm",
        async_mode=False,
    )
    test_case, image = _multimodal_test_case()
    assert test_case.multimodal is True

    score = metric.measure(test_case, _show_indicator=False)

    assert score == 0.25
    assert metric.score == 0.25
    assert metric.success is False
    assert judge.sync_calls == 1
    assert judge.async_calls == 0
    assert (
        "ImageAnalysis should have been chosen over WebSearch." in metric.reason
    )
    assert "No available tools were provided" not in metric.reason

    parts = multimodal_parts(judge.prompts[0])
    assert parts is not None
    assert any(
        isinstance(part, MLLMImage) and part._id == image._id for part in parts
    )
    assert "ImageAnalysis" in judge.prompts[0]


@pytest.mark.asyncio
async def test_async_measure_multimodal_with_available_tools_scores_tool_selection():
    judge = _StubMultimodalJudge(
        score=0.25,
        reason="ImageAnalysis should have been chosen over WebSearch.",
    )
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        eval_mode="llm",
        async_mode=True,
    )
    test_case, image = _multimodal_test_case()
    assert test_case.multimodal is True

    score = await metric.a_measure(test_case, _show_indicator=False)

    assert score == 0.25
    assert metric.score == 0.25
    assert metric.success is False
    assert judge.sync_calls == 0
    assert judge.async_calls == 1
    assert (
        "ImageAnalysis should have been chosen over WebSearch." in metric.reason
    )
    assert "No available tools were provided" not in metric.reason

    parts = multimodal_parts(judge.prompts[0])
    assert parts is not None
    assert any(
        isinstance(part, MLLMImage) and part._id == image._id for part in parts
    )


def test_sync_measure_with_async_mode_true_multimodal_uses_tool_selection():
    judge = _StubMultimodalJudge(score=0.4, reason="Suboptimal tool choice.")
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        eval_mode="llm",
        async_mode=True,
    )
    test_case, _ = _multimodal_test_case()

    metric.measure(test_case, _show_indicator=False)

    assert metric.score == 0.4
    assert metric.success is False
    assert judge.async_calls == 1
    assert "Suboptimal tool choice." in metric.reason


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_multimodal_uses_min_of_tool_calling_and_tool_selection(is_async):
    judge = _StubMultimodalJudge(
        score=1.0,
        reason="Tool selection was appropriate.",
    )
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        eval_mode="llm",
        async_mode=is_async,
    )
    test_case, _ = _multimodal_test_case(
        tools_called=[ToolCall(name="ImageAnalysis")],
        expected_tools=[
            ToolCall(name="ImageAnalysis"),
            ToolCall(name="WebSearch"),
        ],
    )

    if is_async:
        score = await metric.a_measure(test_case, _show_indicator=False)
    else:
        score = metric.measure(test_case, _show_indicator=False)

    assert score == 0.5
    assert metric.score == 0.5
    assert (judge.async_calls if is_async else judge.sync_calls) == 1
    assert "Tool selection was appropriate." in metric.reason


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_non_multimodal_with_available_tools_unchanged(is_async):
    judge = _StubMultimodalJudge(score=0.25, reason="Suboptimal tool choice.")
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        eval_mode="llm",
        async_mode=is_async,
    )
    test_case = _text_test_case()
    assert test_case.multimodal is False

    if is_async:
        score = await metric.a_measure(test_case, _show_indicator=False)
    else:
        score = metric.measure(test_case, _show_indicator=False)

    assert score == 0.25
    assert metric.score == 0.25
    assert (judge.async_calls if is_async else judge.sync_calls) == 1
    assert "Suboptimal tool choice." in metric.reason


@pytest.mark.parametrize("available_tools", [None, []])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_multimodal_without_available_tools_skips_judge(
    available_tools, is_async
):
    judge = _StubMultimodalJudge(score=0.0, reason="Should not be called.")
    metric = ToolCorrectnessMetric(
        available_tools=available_tools,
        model=judge,
        eval_mode="llm",
        async_mode=is_async,
    )
    test_case, _ = _multimodal_test_case()

    if is_async:
        score = await metric.a_measure(test_case, _show_indicator=False)
    else:
        score = metric.measure(test_case, _show_indicator=False)

    assert score == 1.0
    assert metric.score == 1.0
    assert judge.sync_calls == 0
    assert judge.async_calls == 0
    assert (
        "No available tools were provided to assess tool selection criteria"
        in metric.reason
    )


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_multimodal_rejects_non_multimodal_model(is_async):
    judge = _StubMultimodalJudge(multimodal_supported=False)
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        eval_mode="llm",
        async_mode=is_async,
    )
    test_case, _ = _multimodal_test_case()

    with pytest.raises(ValueError, match="does not support multimodal"):
        if is_async:
            await metric.a_measure(test_case, _show_indicator=False)
        else:
            metric.measure(test_case, _show_indicator=False)

    assert judge.sync_calls == 0
    assert judge.async_calls == 0


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_hybrid_mode_multimodal_uses_llm_judge_for_tool_selection(
    is_async,
):
    jev = FakeSystemOneModel(answer_fn=answer_everything())
    judge = _StubMultimodalJudge(score=0.25, reason="LLM judged multimodal.")
    metric = ToolCorrectnessMetric(
        available_tools=_available_tools(),
        model=judge,
        system_one_model=jev,
        eval_mode="hybrid",
        async_mode=is_async,
    )
    test_case, _ = _multimodal_test_case()

    if is_async:
        score = await metric.a_measure(test_case, _show_indicator=False)
    else:
        score = metric.measure(test_case, _show_indicator=False)

    assert score == 0.25
    assert not jev.calls
    assert (judge.async_calls if is_async else judge.sync_calls) == 1
    assert "LLM judged multimodal." in metric.reason
