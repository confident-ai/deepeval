"""OpenTelemetry export of evaluation results (opt-in via
`DEEPEVAL_OTEL_EXPORT_RESULTS=1`).

Every metric score and classifier label of a finished test run becomes one
`gen_ai.evaluation.result` event, as defined by the OpenTelemetry GenAI
semantic conventions:
https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/evaluation.md

Events are emitted through the application's own `LoggerProvider` when it has
set one, and otherwise sent over OTLP as configured by the standard
`OTEL_EXPORTER_OTLP_*` environment variables.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Iterator, List, Optional, Union

from opentelemetry import trace as otel_trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import SERVICE_NAME, Resource

try:
    from opentelemetry.logs import SeverityNumber, get_logger_provider
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
except ImportError:
    # Their names before OpenTelemetry 1.46, which deprecates them.
    from opentelemetry._logs import SeverityNumber, get_logger_provider
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

from deepeval._version import __version__
from deepeval.test_run.api import (
    Classification,
    ConversationalApiTestCase,
    LLMApiTestCase,
)
from deepeval.test_run.test_run import TestRun
from deepeval.tracing.api import (
    BaseApiSpan,
    ExpectationsData,
    MetricData,
    TraceApi,
)


EVENT_NAME = "gen_ai.evaluation.result"
_SCOPE_NAME = "deepeval"

# OpenTelemetry's default queue size and batch size for log records.
_MIN_QUEUE_SIZE = 2048
_FLUSH_EVERY = 512


class EvaluationAttr:
    # OpenTelemetry semantic conventions
    NAME = "gen_ai.evaluation.name"
    SCORE_VALUE = "gen_ai.evaluation.score.value"
    SCORE_LABEL = "gen_ai.evaluation.score.label"
    EXPLANATION = "gen_ai.evaluation.explanation"
    ERROR_TYPE = "error.type"
    # What the conventions have no attribute for
    ERROR_MESSAGE = "deepeval.evaluation.error"
    THRESHOLD = "deepeval.evaluation.threshold"
    MODEL = "deepeval.evaluation.model"
    TEST_CASE_NAME = "deepeval.test_case.name"
    TEST_RUN_IDENTIFIER = "deepeval.test_run.identifier"


class _ResultEvent:
    def __init__(
        self, attributes: Dict[str, Any], context: Optional[Context] = None
    ):
        self.attributes = {
            key: value for key, value in attributes.items() if value is not None
        }
        self.context = context


def export_test_run_to_otel(test_run: TestRun) -> None:
    """Export `test_run`'s results as `gen_ai.evaluation.result` events.

    Never raises: a failed export is reported on stderr and the run goes on.
    """
    try:
        events = list(_iter_events(test_run))
        if not events:
            return
        provider = get_logger_provider()
        if isinstance(provider, LoggerProvider):
            _emit_to_application(provider, events)
        else:
            _emit_over_otlp(events)
    except Exception as e:
        print(
            f"Warning: failed to export evaluation results to OpenTelemetry: {e}",
            file=sys.stderr,
        )


def keep_otel_trace_ids(
    test_case: Union[LLMApiTestCase, ConversationalApiTestCase],
) -> None:
    """Copy the trace ids its spans hold privately onto `test_case`, where they
    survive being saved and loaded."""
    trace = getattr(test_case, "trace", None)
    if trace is None:
        return
    test_case.otel_trace_ids = {
        span.uuid: span._otel_trace_id
        for span in _trace_spans(trace)
        if span._otel_trace_id
    } or None


def _emit_to_application(
    provider: LoggerProvider, events: List[_ResultEvent]
) -> None:
    # Flushing as we go keeps a large run from overflowing the application's
    # queue, which silently drops what does not fit.
    flushed = True
    for start in range(0, len(events), _FLUSH_EVERY):
        _emit(provider, events[start : start + _FLUSH_EVERY])
        flushed = provider.force_flush() and flushed
    if not flushed:
        print(
            "Warning: the application's OpenTelemetry LoggerProvider didn't "
            "confirm the export of all evaluation results.",
            file=sys.stderr,
        )


def _emit_over_otlp(events: List[_ResultEvent]) -> None:
    exporter = _TrackingExporter(_create_otlp_exporter())
    provider = LoggerProvider(resource=_resource(), shutdown_on_exit=False)
    provider.add_log_record_processor(
        BatchLogRecordProcessor(
            exporter, max_queue_size=max(len(events), _MIN_QUEUE_SIZE)
        )
    )
    try:
        _emit(provider, events)
        provider.force_flush()
    finally:
        provider.shutdown()

    if exporter.failed:
        print(
            f"Warning: exported {exporter.exported} of {len(events)} "
            "evaluation results to OpenTelemetry. Check your "
            "OTEL_EXPORTER_OTLP_* environment variables."
            + (f" ({exporter.error})" if exporter.error else ""),
            file=sys.stderr,
        )
    elif exporter.exported:
        print(
            f"Exported {exporter.exported} evaluation results to OpenTelemetry"
        )


def _emit(provider: LoggerProvider, events: List[_ResultEvent]) -> None:
    otel_logger = provider.get_logger(_SCOPE_NAME, __version__)
    for event in events:
        otel_logger.emit(
            event_name=EVENT_NAME,
            severity_number=SeverityNumber.INFO,
            context=event.context,
            attributes=event.attributes,
        )


class _TrackingExporter:
    """Remembers whether batches got through, which the OpenTelemetry SDK only
    logs, and gives up after the first failure instead of retrying an
    unreachable endpoint once per batch."""

    def __init__(self, exporter: Any):
        self._exporter = exporter
        self.exported = 0
        self.failed = False
        self.error: Optional[Exception] = None

    def export(self, batch):
        if self.failed:
            return None
        try:
            result = self._exporter.export(batch)
        except Exception as e:
            self.failed = True
            self.error = e
            return None
        if result.name == "SUCCESS":
            self.exported += len(batch)
        else:
            self.failed = True
        return result

    def shutdown(self):
        self._exporter.shutdown()


def _create_otlp_exporter():
    protocol = (
        os.getenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL")
        or os.getenv("OTEL_EXPORTER_OTLP_PROTOCOL")
        or "http/protobuf"
    ).strip()
    if protocol == "grpc":
        try:
            from opentelemetry.exporter.otlp.proto.grpc.log_exporter import (
                OTLPLogExporter,
            )
        except ImportError:
            from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
                OTLPLogExporter,
            )
    elif protocol == "http/protobuf":
        try:
            from opentelemetry.exporter.otlp.proto.http.log_exporter import (
                OTLPLogExporter,
            )
        except ImportError:
            from opentelemetry.exporter.otlp.proto.http._log_exporter import (
                OTLPLogExporter,
            )
    else:
        raise ValueError(
            f"unsupported OTLP protocol {protocol!r}, "
            "use 'http/protobuf' or 'grpc'"
        )
    return OTLPLogExporter()


def _resource() -> Resource:
    resource = Resource.create()
    service_name = str(resource.attributes.get(SERVICE_NAME, ""))
    if not service_name or service_name.startswith("unknown_service"):
        resource = resource.merge(Resource({SERVICE_NAME: "deepeval"}))
    return resource


def _iter_events(test_run: TestRun) -> Iterator[_ResultEvent]:
    for test_case in [
        *test_run.test_cases,
        *test_run.conversational_test_cases,
    ]:
        yield from _iter_test_case_events(test_case, test_run.identifier)


def _iter_test_case_events(
    test_case: Union[LLMApiTestCase, ConversationalApiTestCase],
    identifier: Optional[str],
) -> Iterator[_ResultEvent]:
    common = {
        EvaluationAttr.TEST_CASE_NAME: test_case.name,
        EvaluationAttr.TEST_RUN_IDENTIFIER: identifier,
    }
    trace = getattr(test_case, "trace", None)
    spans = _trace_spans(trace) if trace is not None else []
    root = next((span for span in spans if span.parent_uuid is None), None)
    trace_ids = getattr(test_case, "otel_trace_ids", None) or {}
    context = _span_context(root, trace_ids)

    # A trace's own metrics are already part of its test case's.
    for metric_data in test_case.metrics_data or []:
        # Expectations are only listed here until the run is saved and loaded.
        if metric_data.expectations_data is not None:
            continue
        yield _ResultEvent(
            {**_metric_attributes(metric_data), **common}, context
        )
    if test_case.expectations_data is not None:
        yield _ResultEvent(
            {
                **_expectations_attributes(test_case.expectations_data),
                **common,
            },
            context,
        )
    for classification in test_case.classifications or []:
        yield _ResultEvent(
            {**_classification_attributes(classification), **common}, context
        )
    for span in spans:
        for metric_data in span.metrics_data or []:
            yield _ResultEvent(
                {**_metric_attributes(metric_data), **common},
                _span_context(span, trace_ids),
            )


def _metric_attributes(metric_data: MetricData) -> Dict[str, Any]:
    label = None
    if metric_data.error is None and metric_data.success is not None:
        label = "pass" if metric_data.success else "fail"
    return {
        EvaluationAttr.NAME: metric_data.name,
        EvaluationAttr.SCORE_VALUE: _as_float(metric_data.score),
        EvaluationAttr.SCORE_LABEL: label,
        EvaluationAttr.EXPLANATION: metric_data.reason,
        EvaluationAttr.THRESHOLD: _as_float(metric_data.threshold),
        EvaluationAttr.MODEL: metric_data.evaluation_model,
        **_error_attributes(metric_data.error),
    }


def _expectations_attributes(data: ExpectationsData) -> Dict[str, Any]:
    return _metric_attributes(
        MetricData(
            name="Expectations",
            threshold=1.0,
            success=data.success,
            score=data.score,
            reason=data.reason,
            evaluationModel=data.evaluation_model,
            error=data.error,
        )
    )


def _classification_attributes(
    classification: Classification,
) -> Dict[str, Any]:
    return {
        EvaluationAttr.NAME: classification.name,
        EvaluationAttr.SCORE_LABEL: classification.label,
        EvaluationAttr.EXPLANATION: classification.reason,
        EvaluationAttr.MODEL: classification.evaluation_model,
        **_error_attributes(classification.error),
    }


def _error_attributes(error: Optional[str]) -> Dict[str, Any]:
    if error is None:
        return {}
    # Results only keep the error's message, which is too varied to be an
    # `error.type`; `_OTHER` is the conventions' fallback for that.
    return {
        EvaluationAttr.ERROR_TYPE: "_OTHER",
        EvaluationAttr.ERROR_MESSAGE: error,
    }


def _as_float(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(value)


def _trace_spans(trace: TraceApi) -> List[BaseApiSpan]:
    return [
        span
        for spans in (
            trace.base_spans,
            trace.agent_spans,
            trace.llm_spans,
            trace.retriever_spans,
            trace.tool_spans,
        )
        for span in spans or []
    ]


def _span_context(
    span: Optional[BaseApiSpan],
    trace_ids: Dict[str, str],
) -> Optional[Context]:
    """Context that parents an event to the evaluated span, or `None` when
    that span doesn't reach the application's own exporters."""
    trace_id = trace_ids.get(span.uuid) if span is not None else None
    if trace_id is None:
        return None
    return otel_trace.set_span_in_context(
        otel_trace.NonRecordingSpan(
            otel_trace.SpanContext(
                trace_id=int(trace_id, 16),
                span_id=int(span.uuid, 16),
                is_remote=True,
                trace_flags=otel_trace.TraceFlags(
                    otel_trace.TraceFlags.SAMPLED
                ),
            )
        ),
        Context(),
    )
