from deepeval.tracing.context import (
    current_span_context,
    current_trace_context,
    update_current_span,
    update_current_trace,
)
from deepeval.tracing.types import BaseSpan, Trace, TraceSpanStatus


def _base_span() -> BaseSpan:
    return BaseSpan(
        uuid="span-uuid",
        trace_uuid="trace-uuid",
        parent_uuid=None,
        start_time=0.0,
        name="span",
        status=TraceSpanStatus.IN_PROGRESS,
    )


def _trace() -> Trace:
    return Trace(
        uuid="trace-uuid",
        status=TraceSpanStatus.IN_PROGRESS,
        root_spans=[],
        start_time=0.0,
    )


class TestUpdateCurrentSpanFalsyValues:
    def test_falsy_values_are_recorded_on_span(self):
        span = _base_span()
        token = current_span_context.set(span)
        try:
            update_current_span(
                input="",
                output=0,
                expected_output="",
                retrieval_context=[],
                context=[],
                tools_called=[],
                expected_tools=[],
                metadata={},
                metrics=[],
            )
        finally:
            current_span_context.reset(token)

        assert span.input == ""
        assert span.output == 0
        assert span.expected_output == ""
        assert span.retrieval_context == []
        assert span.context == []
        assert span.tools_called == []
        assert span.expected_tools == []
        assert span.metadata == {}
        assert span.metrics == []

    def test_false_boolean_input_and_output_are_recorded_on_span(self):
        span = _base_span()
        token = current_span_context.set(span)
        try:
            update_current_span(input=False, output=False)
        finally:
            current_span_context.reset(token)

        assert span.input is False
        assert span.output is False

    def test_omitted_fields_are_left_untouched_on_span(self):
        span = _base_span()
        span.input = "existing"
        span.metadata = {"k": "v"}
        token = current_span_context.set(span)
        try:
            update_current_span(output=0)
        finally:
            current_span_context.reset(token)

        assert span.input == "existing"
        assert span.metadata == {"k": "v"}
        assert span.output == 0


class TestUpdateCurrentTraceFalsyValues:
    def test_falsy_values_are_recorded_on_trace(self):
        trace = _trace()
        token = current_trace_context.set(trace)
        try:
            update_current_trace(
                input="",
                output=False,
                expected_output="",
                retrieval_context=[],
                context=[],
                tools_called=[],
                expected_tools=[],
                tags=[],
                metadata={},
                metrics=[],
            )
        finally:
            current_trace_context.reset(token)

        assert trace.input == ""
        assert trace.output is False
        assert trace.expected_output == ""
        assert trace.retrieval_context == []
        assert trace.context == []
        assert trace.tools_called == []
        assert trace.expected_tools == []
        assert trace.tags == []
        assert trace.metadata == {}
        assert trace.metrics == []

    def test_omitted_fields_are_left_untouched_on_trace(self):
        trace = _trace()
        trace.input = "existing"
        trace.tags = ["t1"]
        token = current_trace_context.set(trace)
        try:
            update_current_trace(output=0)
        finally:
            current_trace_context.reset(token)

        assert trace.input == "existing"
        assert trace.tags == ["t1"]
        assert trace.output == 0
