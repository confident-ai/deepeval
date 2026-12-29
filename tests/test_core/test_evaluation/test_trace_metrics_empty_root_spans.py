from importlib import import_module
from time import perf_counter

import pytest

from deepeval.dataset import Golden
from deepeval.errors import MissingTestCaseParamsError
from deepeval.evaluate.configs import DisplayConfig, ErrorConfig
from deepeval.evaluate.execute.agentic import _a_execute_trace_test_case
from deepeval.evaluate.execute.loop import execute_agentic_test_cases_from_loop
from deepeval.metrics import BaseMetric
from deepeval.test_run.api import LLMApiTestCase
from deepeval.tracing.api import TraceApi
from deepeval.tracing.context import current_trace_context
from deepeval.tracing.tracing import Trace
from deepeval.tracing.types import TraceSpanStatus

loop_mod = import_module("deepeval.evaluate.execute.loop")


class RecordingTraceMetric(BaseMetric):
    requires_trace = True

    def __init__(self, *, require_trace_dict: bool = False):
        self.threshold = 0.5
        self.async_mode = True
        self.verbose_mode = False
        self.require_trace_dict = require_trace_dict
        self.seen_trace_dicts = []
        self.seen_inputs = []

    def measure(self, test_case, *args, **kwargs):
        self.seen_trace_dicts.append(getattr(test_case, "_trace_dict", None))
        self.seen_inputs.append(test_case.input)
        if self.require_trace_dict and test_case._trace_dict is None:
            self.error = "trace dict missing"
            raise MissingTestCaseParamsError(self.error)
        self.score = 1.0
        self.reason = "evaluated without spans"
        self.success = True
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)

    @property
    def __name__(self):
        return "RecordingTraceMetric"


def _empty_root_trace(metrics) -> Trace:
    now = perf_counter()
    return Trace(
        uuid="trace-empty-roots",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[],
        start_time=now,
        end_time=now,
        input="user prompt",
        output="assistant answer",
        metrics=metrics,
    )


@pytest.mark.asyncio
async def test_async_trace_metric_handles_empty_root_spans():
    metric = RecordingTraceMetric()
    trace = _empty_root_trace([metric])
    trace_api = TraceApi(
        uuid=trace.uuid,
        baseSpans=[],
        agentSpans=[],
        llmSpans=[],
        retrieverSpans=[],
        toolSpans=[],
        startTime="0",
        endTime="1",
    )
    api_test_case = LLMApiTestCase(
        name="case-0",
        input="user prompt",
        actualOutput="assistant answer",
        order=0,
    )

    await _a_execute_trace_test_case(
        trace=trace,
        trace_api=trace_api,
        api_test_case=api_test_case,
        ignore_errors=False,
        skip_on_missing_params=False,
        show_indicator=False,
        verbose_mode=False,
        progress=None,
        pbar_eval_id=None,
        _use_bar_indicator=False,
    )

    assert metric.seen_trace_dicts == [None]
    assert metric.seen_inputs == ["user prompt"]
    assert len(trace_api.metrics_data) == 1
    assert trace_api.metrics_data[0].score == 1.0
    assert api_test_case.success is True


@pytest.mark.asyncio
async def test_async_trace_metric_skips_cleanly_on_missing_trace_dict():
    metric = RecordingTraceMetric(require_trace_dict=True)
    trace = _empty_root_trace([metric])
    trace_api = TraceApi(
        uuid=trace.uuid,
        baseSpans=[],
        agentSpans=[],
        llmSpans=[],
        retrieverSpans=[],
        toolSpans=[],
        startTime="0",
        endTime="1",
    )
    api_test_case = LLMApiTestCase(
        name="case-0",
        input="user prompt",
        actualOutput="assistant answer",
        order=0,
    )

    await _a_execute_trace_test_case(
        trace=trace,
        trace_api=trace_api,
        api_test_case=api_test_case,
        ignore_errors=False,
        skip_on_missing_params=True,
        show_indicator=False,
        verbose_mode=False,
        progress=None,
        pbar_eval_id=None,
        _use_bar_indicator=False,
    )

    assert metric.skipped is True
    assert trace_api.metrics_data == []


def test_sync_loop_trace_metric_handles_empty_root_spans(monkeypatch):
    metric = RecordingTraceMetric()
    golden = Golden(input="user prompt", actual_output="assistant answer")
    test_results = []
    real_create_api_trace = loop_mod.create_api_trace

    def _create_empty_root_api_trace(*, trace, golden):
        trace.root_spans.clear()
        return real_create_api_trace(trace=trace, golden=golden)

    monkeypatch.setattr(
        loop_mod, "create_api_trace", _create_empty_root_api_trace
    )

    for yielded in execute_agentic_test_cases_from_loop(
        goldens=[golden],
        trace_metrics=[metric],
        test_results=test_results,
        display_config=DisplayConfig(show_indicator=False, print_results=False),
        error_config=ErrorConfig(ignore_errors=False),
    ):
        assert yielded is golden
        current_trace = current_trace_context.get()
        current_trace.output = "assistant answer"

    assert metric.seen_trace_dicts == [None]
    assert metric.seen_inputs == ["user prompt"]
    assert len(test_results) == 1
    assert test_results[0].metrics_data[0].score == 1.0
    assert test_results[0].success is True
