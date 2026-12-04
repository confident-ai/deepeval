from time import perf_counter
from typing import Any

import pytest

from deepeval.evaluate.execute.agentic import (
    _a_execute_span_test_case,
    _a_execute_trace_test_case,
)
from deepeval.metrics import BaseMetric
from deepeval.test_case import ToolCall
from deepeval.test_run.api import LLMApiTestCase, TraceApi
from deepeval.tracing.api import TraceSpanApiStatus
from deepeval.tracing.types import AgentSpan, Trace, TraceSpanStatus


class RecordingMetric(BaseMetric):
    def __init__(self, requires_trace: bool = False):
        self.requires_trace = requires_trace
        self.threshold = 0.5
        self.score = None
        self.reason = None
        self.success = None
        self.error = None
        self.strict_mode = False
        self.evaluation_model = None
        self.evaluation_cost = None
        self.verbose_logs = None
        self.skipped = False
        self.seen_test_cases = []

    @property
    def __name__(self):
        return f"RecordingMetric(requires_trace={self.requires_trace})"

    async def a_measure(self, test_case, *args, **kwargs):
        self.seen_test_cases.append(test_case)
        self.score = 1.0
        self.success = True
        return self.score

    def measure(self, test_case, *args, **kwargs):
        raise NotImplementedError

    def is_successful(self):
        return bool(self.success)


def _make_api_test_case(expectations=None) -> LLMApiTestCase:
    return LLMApiTestCase(
        name="falsy-input-test",
        input="fallback_api_input",
        order=0,
        expectations=expectations,
        metricsData=[],
        trace=TraceApi(
            uuid="trace-1",
            baseSpans=[],
            agentSpans=[],
            llmSpans=[],
            retrieverSpans=[],
            toolSpans=[],
            startTime="2026-01-01T00:00:00Z",
            endTime="2026-01-01T00:00:01Z",
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("falsy_input", ["", 0, False, [], {}])
@pytest.mark.parametrize("requires_trace", [False, True])
async def test_execute_span_preserves_falsy_input(
    falsy_input: Any, requires_trace: bool
):
    now = perf_counter()
    metric = RecordingMetric(requires_trace=requires_trace)
    tools_called = [ToolCall(name="search")]
    expected_tools = [ToolCall(name="search")]
    span = AgentSpan(
        uuid="span-falsy",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace-1",
        parent_uuid=None,
        start_time=now,
        end_time=now,
        name="agent",
        input=falsy_input,
        output="agent-output",
        tools_called=tools_called,
        expected_tools=expected_tools,
        metrics=[metric],
    )
    trace = Trace(
        uuid="trace-1",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[span],
        start_time=now,
        end_time=now,
        input=falsy_input,
        output="agent-output",
    )
    api_test_case = _make_api_test_case()

    await _a_execute_span_test_case(
        span=span,
        current_trace=trace,
        trace_api=api_test_case.trace,
        api_test_case=api_test_case,
        ignore_errors=False,
        skip_on_missing_params=False,
        show_indicator=False,
        verbose_mode=None,
        progress=None,
        pbar_eval_id=None,
        test_run_manager=None,
        _use_bar_indicator=False,
    )

    api_span = api_test_case.trace.agent_spans[0]
    assert api_span.status == TraceSpanApiStatus.SUCCESS.value
    assert api_span.error is None
    assert len(metric.seen_test_cases) == 1
    seen = metric.seen_test_cases[0]
    assert seen.input == str(falsy_input)
    assert seen.actual_output == "agent-output"
    assert seen.tools_called == tools_called
    assert seen.expected_tools == expected_tools


@pytest.mark.asyncio
async def test_execute_span_errors_when_input_is_none():
    now = perf_counter()
    metric = RecordingMetric(requires_trace=False)
    span = AgentSpan(
        uuid="span-none",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace-1",
        parent_uuid=None,
        start_time=now,
        end_time=now,
        name="agent",
        input=None,
        output="agent-output",
        metrics=[metric],
    )
    trace = Trace(
        uuid="trace-1",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[span],
        start_time=now,
        end_time=now,
    )
    api_test_case = _make_api_test_case()

    await _a_execute_span_test_case(
        span=span,
        current_trace=trace,
        trace_api=api_test_case.trace,
        api_test_case=api_test_case,
        ignore_errors=False,
        skip_on_missing_params=False,
        show_indicator=False,
        verbose_mode=None,
        progress=None,
        pbar_eval_id=None,
        test_run_manager=None,
        _use_bar_indicator=False,
    )

    api_span = api_test_case.trace.agent_spans[0]
    assert api_span.status == TraceSpanApiStatus.ERRORED.value
    assert "Span has metrics but no LLMTestCase" in (api_span.error or "")
    assert metric.seen_test_cases == []


@pytest.mark.asyncio
@pytest.mark.parametrize("falsy_input", ["", 0, False, [], {}])
@pytest.mark.parametrize("requires_trace", [False, True])
async def test_execute_trace_preserves_falsy_input(
    falsy_input: Any, requires_trace: bool
):
    now = perf_counter()
    metric = RecordingMetric(requires_trace=requires_trace)
    tools_called = [ToolCall(name="lookup")]
    expected_tools = [ToolCall(name="lookup")]
    root_span = AgentSpan(
        uuid="root-falsy",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace-1",
        parent_uuid=None,
        start_time=now,
        end_time=now,
        name="agent",
    )
    trace = Trace(
        uuid="trace-1",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[root_span],
        start_time=now,
        end_time=now,
        input=falsy_input,
        output="trace-output",
        tools_called=tools_called,
        expected_tools=expected_tools,
        metrics=[metric],
    )
    api_test_case = _make_api_test_case()

    await _a_execute_trace_test_case(
        trace=trace,
        trace_api=api_test_case.trace,
        api_test_case=api_test_case,
        ignore_errors=False,
        skip_on_missing_params=False,
        show_indicator=False,
        verbose_mode=None,
        progress=None,
        pbar_eval_id=None,
        _use_bar_indicator=False,
    )

    assert api_test_case.trace.status in {
        TraceSpanApiStatus.SUCCESS,
        TraceSpanApiStatus.SUCCESS.value,
    }
    assert root_span.error is None
    assert len(metric.seen_test_cases) == 1
    seen = metric.seen_test_cases[0]
    assert seen.input == str(falsy_input)
    assert seen.actual_output == "trace-output"
    assert seen.tools_called == tools_called
    assert seen.expected_tools == expected_tools


@pytest.mark.asyncio
async def test_execute_trace_errors_when_input_is_none_without_expectations():
    now = perf_counter()
    metric = RecordingMetric(requires_trace=False)
    root_span = AgentSpan(
        uuid="root-none",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace-1",
        parent_uuid=None,
        start_time=now,
        end_time=now,
        name="agent",
    )
    trace = Trace(
        uuid="trace-1",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[root_span],
        start_time=now,
        end_time=now,
        input=None,
        output="trace-output",
        metrics=[metric],
    )
    api_test_case = _make_api_test_case(expectations=None)

    await _a_execute_trace_test_case(
        trace=trace,
        trace_api=api_test_case.trace,
        api_test_case=api_test_case,
        ignore_errors=False,
        skip_on_missing_params=False,
        show_indicator=False,
        verbose_mode=None,
        progress=None,
        pbar_eval_id=None,
        _use_bar_indicator=False,
    )

    assert api_test_case.trace.status == TraceSpanApiStatus.ERRORED.value
    assert "Trace has metrics but no LLMTestCase" in (root_span.error or "")
    assert metric.seen_test_cases == []
