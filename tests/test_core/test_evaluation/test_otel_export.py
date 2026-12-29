"""Tests for deepeval/evaluate/otel_export.py."""

import pytest
from opentelemetry.sdk.resources import SERVICE_NAME
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

try:
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import (
        BatchLogRecordProcessor,
        InMemoryLogRecordExporter,
        LogRecordExportResult,
    )
except ImportError:
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import (
        BatchLogRecordProcessor,
        InMemoryLogRecordExporter,
        LogRecordExportResult,
    )

from deepeval import evaluate
from deepeval.evaluate import otel_export
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.evaluate.otel_export import EVENT_NAME, export_test_run_to_otel
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run.api import (
    Classification,
    ConversationalApiTestCase,
    LLMApiTestCase,
)
from deepeval.test_run.stream import _completed_event
from deepeval.test_run.test_run import (
    UPLOAD_EXCLUDED_TEST_CASE_FIELDS,
    TestRun as _TestRun,
    TestRunManager as _TestRunManager,
)
from deepeval.tracing.api import (
    BaseApiSpan,
    ExpectationsData,
    MetricData,
    SpanApiType,
    TraceApi,
    TraceSpanApiStatus,
)
from deepeval.tracing import observe
from deepeval.tracing.context import current_trace_context
from deepeval.tracing.otel.setup import (
    ensure_confident_trace,
    shutdown_confident_trace,
)

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
DEEPEVAL_TRACE_ID = "283f7e24-b094-48cc-9a8b-a46bc0314b88"
ROOT_ID = "b7ad6b7169203331"
CHILD_ID = "00f067aa0ba902b7"
TIME = "2026-01-01T00:00:00.000Z"


class _FailingExporter:
    def __init__(self, error=None):
        self.calls = 0
        self.error = error

    def export(self, batch):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return LogRecordExportResult.FAILURE

    def shutdown(self):
        pass


@pytest.fixture
def app_exporter(monkeypatch):
    """An application that set up its own LoggerProvider."""
    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider(shutdown_on_exit=False)
    provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
    monkeypatch.setattr(otel_export, "get_logger_provider", lambda: provider)
    yield exporter
    provider.shutdown()


@pytest.fixture
def otlp_exporter(monkeypatch):
    """An application without one, so events go through the OTLP exporter."""
    exporter = InMemoryLogRecordExporter()
    monkeypatch.setattr(otel_export, "get_logger_provider", lambda: None)
    monkeypatch.setattr(otel_export, "_create_otlp_exporter", lambda: exporter)
    return exporter


def _records(exporter):
    return [data.log_record for data in exporter.get_finished_logs()]


def _metric(name="Relevancy", **kwargs):
    return MetricData(name=name, **{"score": 1, "success": True, **kwargs})


def _test_case(metrics_data=None, **kwargs):
    return LLMApiTestCase(
        name="case", input="hi", metricsData=metrics_data, **kwargs
    )


def _test_run(*test_cases, **kwargs):
    return _TestRun(testCases=list(test_cases), **kwargs)


def _span(uuid, parent_uuid=None, metrics_data=None):
    return BaseApiSpan(
        uuid=uuid,
        name="span",
        status=TraceSpanApiStatus.SUCCESS,
        type=SpanApiType.BASE,
        parentUuid=parent_uuid,
        startTime=TIME,
        endTime=TIME,
        metricsData=metrics_data,
    )


def _trace(uuid=TRACE_ID, metrics_data=None):
    return TraceApi(
        uuid=uuid,
        # Children can be listed ahead of their root.
        llmSpans=[_span(CHILD_ID, ROOT_ID, [_metric("Span metric")])],
        agentSpans=[_span(ROOT_ID)],
        startTime=TIME,
        endTime=TIME,
        metricsData=metrics_data,
    )


class TestEventAttributes:
    def test_metric(self, app_exporter):
        metric = _metric(
            score=0,
            success=False,
            threshold=0.5,
            reason="Off topic",
            evaluationModel="gpt-5",
        )
        export_test_run_to_otel(
            _test_run(_test_case([metric]), identifier="nightly")
        )

        (record,) = _records(app_exporter)
        assert record.event_name == EVENT_NAME == "gen_ai.evaluation.result"
        assert dict(record.attributes) == {
            "gen_ai.evaluation.name": "Relevancy",
            "gen_ai.evaluation.score.value": 0.0,
            "gen_ai.evaluation.score.label": "fail",
            "gen_ai.evaluation.explanation": "Off topic",
            "deepeval.evaluation.threshold": 0.5,
            "deepeval.evaluation.model": "gpt-5",
            "deepeval.test_case.name": "case",
            "deepeval.test_run.identifier": "nightly",
        }
        # The conventions type the score as a double, and metrics return ints.
        score = record.attributes["gen_ai.evaluation.score.value"]
        assert isinstance(score, float)

    def test_errored_metric_has_no_verdict(self, app_exporter):
        metric = _metric(score=None, success=False, error="Rate limited")
        export_test_run_to_otel(_test_run(_test_case([metric])))

        (record,) = _records(app_exporter)
        assert dict(record.attributes) == {
            "gen_ai.evaluation.name": "Relevancy",
            "error.type": "_OTHER",
            "deepeval.evaluation.error": "Rate limited",
            "deepeval.test_case.name": "case",
        }

    def test_classification_exports_its_label(self, app_exporter):
        classification = Classification(
            name="Sentiment", label="negative", success=False, reason="Rude"
        )
        export_test_run_to_otel(
            _test_run(_test_case(classifications=[classification]))
        )

        (record,) = _records(app_exporter)
        assert dict(record.attributes) == {
            "gen_ai.evaluation.name": "Sentiment",
            "gen_ai.evaluation.score.label": "negative",
            "gen_ai.evaluation.explanation": "Rude",
            "deepeval.test_case.name": "case",
        }

    def test_conversational_test_case(self, app_exporter):
        test_case = ConversationalApiTestCase(
            name="chat", metricsData=[_metric("Role adherence")]
        )
        export_test_run_to_otel(_TestRun(conversationalTestCases=[test_case]))

        (record,) = _records(app_exporter)
        assert record.attributes["deepeval.test_case.name"] == "chat"

    def test_never_exports_test_case_content(self, app_exporter):
        test_case = _test_case([_metric()], actualOutput="secret output")
        test_case.input = "secret input"
        export_test_run_to_otel(_test_run(test_case))

        (record,) = _records(app_exporter)
        assert "secret" not in str(dict(record.attributes))
        assert record.body is None

    @pytest.mark.parametrize("saved_and_loaded", [False, True])
    def test_expectations(self, app_exporter, saved_and_loaded):
        """Saving a run drops their row from the metrics data."""
        test_case = _test_case([_metric()])
        test_case.update_metric_data(
            _metric(
                "Expectations",
                score=0,
                success=False,
                expectationsData=ExpectationsData(
                    success=False, score=0, reason="Missed one"
                ),
            )
        )
        test_run = _test_run(test_case)
        if saved_and_loaded:
            test_run = _TestRun.model_validate_json(
                test_run.model_dump_json(by_alias=True, exclude_none=True)
            )
        export_test_run_to_otel(test_run)

        relevancy, expectations = _records(app_exporter)
        assert relevancy.attributes["gen_ai.evaluation.name"] == "Relevancy"
        assert dict(expectations.attributes) == {
            "gen_ai.evaluation.name": "Expectations",
            "gen_ai.evaluation.score.value": 0.0,
            "gen_ai.evaluation.score.label": "fail",
            "gen_ai.evaluation.explanation": "Missed one",
            "deepeval.evaluation.threshold": 1.0,
            "deepeval.test_case.name": "case",
        }


class TestSpanCorrelation:
    def test_events_are_parented_to_the_evaluated_span(self, app_exporter):
        metric = _metric("Trace metric")
        test_case = _test_case([metric], trace=_trace(metrics_data=[metric]))
        test_case.otel_trace_ids = {ROOT_ID: TRACE_ID, CHILD_ID: TRACE_ID}
        export_test_run_to_otel(_test_run(test_case))

        # The trace's own copy of its metric isn't exported a second time.
        assert {
            r.attributes["gen_ai.evaluation.name"]: (r.trace_id, r.span_id)
            for r in _records(app_exporter)
        } == {
            "Trace metric": (int(TRACE_ID, 16), int(ROOT_ID, 16)),
            "Span metric": (int(TRACE_ID, 16), int(CHILD_ID, 16)),
        }
        assert len(_records(app_exporter)) == 2

    @pytest.mark.parametrize("on_application_provider", [True, False])
    def test_only_spans_on_the_application_provider_keep_their_trace_id(
        self, shutdown_confident_trace_after, on_application_provider
    ):
        shutdown_confident_trace()
        application = TracerProvider(shutdown_on_exit=False)
        assert ensure_confident_trace(
            exporter=InMemorySpanExporter(),
            tracer_provider=application if on_application_provider else None,
        )
        collected = []

        @observe()
        def app():
            collected.append(current_trace_context.get())

        app()
        (span,) = collected[0].root_spans
        assert (span._otel_trace_id is not None) == on_application_provider

    def test_ids_survive_saving_the_run(
        self, monkeypatch, tmp_path, app_exporter
    ):
        monkeypatch.setenv("DEEPEVAL_OTEL_EXPORT_RESULTS", "1")
        trace = _trace(uuid=DEEPEVAL_TRACE_ID)
        for span in [*trace.llm_spans, *trace.agent_spans]:
            span._otel_trace_id = TRACE_ID
        manager = _TestRunManager()
        manager.save_to_disk = True
        manager.temp_file_path = str(tmp_path / "run.json")
        manager.create_test_run()
        manager.update_test_run(
            _test_case([_metric()], trace=trace),
            LLMTestCase(input="hi", actual_output="hello"),
        )
        test_run = manager.get_test_run()
        manager.export_test_run_to_otel()

        assert [(r.trace_id, r.span_id) for r in _records(app_exporter)] == [
            (int(TRACE_ID, 16), int(ROOT_ID, 16)),
            (int(TRACE_ID, 16), int(CHILD_ID, 16)),
        ]
        uploads = [
            test_run.model_dump(exclude=UPLOAD_EXCLUDED_TEST_CASE_FIELDS),
            _completed_event(test_run.test_cases[0]),
        ]
        assert TRACE_ID not in str(uploads)

    def test_spans_the_application_never_exports_are_not_referenced(
        self, app_exporter
    ):
        trace = _trace()
        export_test_run_to_otel(_test_run(_test_case([_metric()], trace=trace)))

        records = _records(app_exporter)
        assert len(records) == 2
        assert not any(r.trace_id or r.span_id for r in records)


class TestDelivery:
    @pytest.mark.parametrize("target", ["app_exporter", "otlp_exporter"])
    def test_large_runs_are_not_truncated(self, request, target):
        """The SDK's queue holds 2048 records and drops the rest."""
        exporter = request.getfixturevalue(target)
        test_cases = [_test_case([_metric()]) for _ in range(5000)]
        export_test_run_to_otel(_test_run(*test_cases))
        assert len(_records(exporter)) == 5000

    @pytest.mark.parametrize(
        "error", [None, ConnectionError("connection refused")]
    )
    def test_failure_warns_and_gives_up_after_one_batch(
        self, monkeypatch, otlp_exporter, capsys, error
    ):
        failing = _FailingExporter(error)
        monkeypatch.setattr(
            otel_export, "_create_otlp_exporter", lambda: failing
        )
        test_cases = [_test_case([_metric()]) for _ in range(2000)]
        export_test_run_to_otel(_test_run(*test_cases))

        assert failing.calls == 1
        err = capsys.readouterr().err
        assert "exported 0 of 2000" in err
        assert error is None or str(error) in err

    def test_unconfirmed_flush_warns(self, monkeypatch, app_exporter, capsys):
        monkeypatch.setattr(LoggerProvider, "force_flush", lambda self: False)
        export_test_run_to_otel(_test_run(_test_case([_metric()])))
        assert "didn't confirm" in capsys.readouterr().err

    def test_unsupported_protocol_warns(self, monkeypatch, capsys):
        monkeypatch.setattr(otel_export, "get_logger_provider", lambda: None)
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json")
        export_test_run_to_otel(_test_run(_test_case([_metric()])))
        assert "http/json" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "variables, transport",
        [
            ({}, "http"),
            ({"OTEL_EXPORTER_OTLP_PROTOCOL": "grpc"}, "grpc"),
            (
                {
                    "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
                    "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL": "http/protobuf",
                },
                "http",
            ),
        ],
    )
    def test_protocol(self, monkeypatch, variables, transport):
        for name in (
            "OTEL_EXPORTER_OTLP_PROTOCOL",
            "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL",
        ):
            monkeypatch.delenv(name, raising=False)
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        exporter = otel_export._create_otlp_exporter()
        try:
            assert f".proto.{transport}." in type(exporter).__module__
        finally:
            exporter.shutdown()

    @pytest.mark.parametrize(
        "configured, expected", [(None, "deepeval"), ("my-app", "my-app")]
    )
    def test_service_name(self, monkeypatch, configured, expected):
        monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES", raising=False)
        monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
        if configured:
            monkeypatch.setenv("OTEL_SERVICE_NAME", configured)
        assert otel_export._resource().attributes[SERVICE_NAME] == expected


class _LengthMetric(BaseMetric):
    def __init__(self):
        self.threshold = 0.5
        self.async_mode = False

    def measure(self, test_case, *args, **kwargs):
        self.score = 1.0
        self.success = True
        self.reason = "Long enough"
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.success

    @property
    def __name__(self):
        return "Length"


class TestEvaluate:
    def _evaluate(self):
        return evaluate(
            [LLMTestCase(input="hi", actual_output="hello")],
            [_LengthMetric()],
            async_config=AsyncConfig(run_async=False),
            display_config=DisplayConfig(
                show_indicator=False,
                print_results=False,
                inspect_after_run=False,
            ),
        )

    def test_exports_when_enabled(self, monkeypatch, app_exporter):
        monkeypatch.setenv("DEEPEVAL_OTEL_EXPORT_RESULTS", "1")
        self._evaluate()
        (record,) = _records(app_exporter)
        assert record.attributes["gen_ai.evaluation.name"] == "Length"

    def test_off_by_default(self, app_exporter):
        self._evaluate()
        assert _records(app_exporter) == []

    def test_export_error_does_not_break_the_run(self, monkeypatch, capsys):
        def fail(_):
            raise RuntimeError("boom")

        monkeypatch.setenv("DEEPEVAL_OTEL_EXPORT_RESULTS", "1")
        monkeypatch.setattr(otel_export, "_iter_events", fail)
        assert self._evaluate().test_results[0].success
        assert "boom" in capsys.readouterr().err

    def test_manager_without_a_run(self, monkeypatch, app_exporter):
        monkeypatch.setenv("DEEPEVAL_OTEL_EXPORT_RESULTS", "1")
        _TestRunManager().export_test_run_to_otel()
        assert _records(app_exporter) == []
