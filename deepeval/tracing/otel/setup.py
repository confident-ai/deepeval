"""Run confident-trace as deepeval's tracing engine.

deepeval starts confident-trace itself. ``DeepEvalSpanBridge`` collects the
spans of deepeval-owned traces in-process, and confident-trace exports the rest
to Confident AI over OTLP under deepeval's API key.
"""

import inspect
import logging
import threading
from contextlib import nullcontext
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.context import Context
from opentelemetry.trace import Span as OtelSpan
from opentelemetry.sdk.trace import (
    ReadableSpan,
    Span,
    SpanProcessor,
    TracerProvider,
)
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from deepeval.config.settings import get_settings
from deepeval.confident.api import get_confident_api_key
from deepeval.tracing.otel.attributes import ConfidentAttr
from deepeval.tracing.otel.bridge import (
    OBSERVE_SCOPE,
    DeepEvalSpanBridge,
    RemoteSpanExporter,
    drop_from_export,
    trace_field_attributes,
)
from deepeval.tracing.otel.utils import otlp_traces_endpoint
from deepeval.tracing.tracing import trace_manager
from deepeval.tracing.types import BaseSpan
from deepeval.tracing.utils import make_json_serializable, tracing_enabled

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "confident-trace is not installed. Install it with "
    "`pip install confident-trace`."
)

# Above confident-trace's 16 KiB default so evaluated content such as
# retrieval context survives capture, while OTLP batches stay small.
_MAX_CONTENT_BYTES = 64 * 1024

_lock = threading.Lock()
_runtime: Any = None
_bridge: Optional[DeepEvalSpanBridge] = None
_tracer: Any = None
_instrumented: Set[str] = set()
# Libraries traced only while an evaluation runs, and what turns each off.
_automatic: Dict[str, List[Callable[[], None]]] = {}
_automatic_users = 0
# Changes on shutdown, so a stale stop can't end a later evaluation's tracing.
_automatic_generation = 0
# The attributes integrations start their spans with, by instrumentation scope
# or a prefix of its dotted name.
_scope_defaults: Dict[str, Dict[str, Any]] = {}
# deepeval's processors on the application's global provider, once joined.
_joined: Optional["_Joined"] = None


def ensure_confident_trace(
    instrumentations: Iterable[str] = (),
    *,
    exporter: Optional[SpanExporter] = None,
    tracer_provider: Optional[TracerProvider] = None,
    global_provider: bool = False,
) -> bool:
    """Start confident-trace once, then enable any ``instrumentations`` not on.

    ``exporter`` and ``tracer_provider`` replace the Confident AI exporter and
    the global provider, and only apply to the call that starts
    confident-trace. ``global_provider`` is for integrations whose framework
    creates its spans on the global provider: see ``_share_global_provider``.
    Returns whether confident-trace is running.
    """
    try:
        import confident_trace
        from confident_trace.integrations import registry
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error

    global _runtime, _bridge
    with _lock:
        if _runtime is None or not _runtime.active:
            if _bridge is not None:
                _bridge.shutdown()
            _detach()
            _instrumented.clear()
            bridge = DeepEvalSpanBridge()
            runtime = confident_trace.init(
                exporter=RemoteSpanExporter(
                    exporter or ConfidentOtlpExporter()
                ),
                tracer_provider=tracer_provider,
                global_provider=_shares_global_provider(),
                instrumentations=(),
                max_content_bytes=_MAX_CONTENT_BYTES,
            )
            if not runtime.active:
                return False
            runtime.provider.add_span_processor(_ScopeDefaults())
            runtime.provider.add_span_processor(bridge)
            global _tracer
            _runtime, _bridge = runtime, bridge
            _tracer = runtime.provider.get_tracer(OBSERVE_SCOPE)
        names = [
            name
            for name in dict.fromkeys(instrumentations)
            if name not in _instrumented
        ]
        if global_provider:
            _share_global_provider()
        fresh = []
        for name in names:
            undo = _automatic.pop(name, None)
            if undo is None:
                fresh.append(name)
            elif global_provider:
                # An evaluation turned it on before the global provider was
                # shared, which decides whether its telemetry is turned on.
                _undo(name, undo)
                fresh.append(name)
            else:
                # An integration keeps a library an evaluation turned on.
                _runtime.undo.extend(undo)
        if fresh:
            # ``init`` only instruments at start-up; the registry is how an
            # integration joins a confident-trace that is already running.
            _runtime.undo.extend(registry.instrument(_runtime, fresh))
        _instrumented.update(names)
        return True


def _shares_global_provider() -> bool:
    """Whether confident-trace's provider becomes the global one when none is
    set, so other OpenTelemetry spans are traced too. Off unless
    ``DEEPEVAL_GLOBAL_TRACER_PROVIDER`` is true, so the application's own
    OpenTelemetry setup is never rejected."""
    return get_settings().DEEPEVAL_GLOBAL_TRACER_PROVIDER is True


def _share_global_provider() -> None:
    """Send the spans frameworks create on the global provider to deepeval.

    Only integrations the user sets up do this. confident-trace's provider
    becomes the global one when none is set. Otherwise deepeval's processors
    join the application's provider: its exporters stay as they are, and
    deepeval's own spans never reach them. Call with ``_lock`` held.
    """
    global _joined
    current = otel_trace.get_tracer_provider()
    if current is _runtime.provider or _joined is not None:
        return
    if isinstance(current, otel_trace.ProxyTracerProvider):
        otel_trace.set_tracer_provider(_runtime.provider)
    elif callable(getattr(current, "add_span_processor", None)):
        processors = (_runtime.processor, _ScopeDefaults(), _bridge)
        _joined = _Joined([p for p in processors if p is not None])
        current.add_span_processor(_joined)
    else:
        logger.warning(
            "deepeval can't trace spans on the global tracer provider, a %s, "
            "because it doesn't accept span processors.",
            type(current).__name__,
        )


def _detach() -> None:
    """Take deepeval's processors off the application's provider, before
    confident-trace stops or starts again. Call with ``_lock`` held."""
    global _joined
    if _joined is not None:
        _joined.detach()
        _joined = None


def _automatic_instrumentations() -> Tuple[str, ...]:
    """Every library confident-trace can trace: the documented default of
    ``confident_trace.init``. Libraries that aren't installed are skipped."""
    import confident_trace

    parameter = inspect.signature(confident_trace.init).parameters
    return tuple(parameter["instrumentations"].default)


def start_automatic_tracing() -> Callable[[], None]:
    """Trace every installed library confident-trace supports, such as the
    OpenAI SDK or LangChain, until the returned function is called.

    Evaluations call this so the user's code is traced without setting up an
    integration. Libraries an integration turned on stay on, and overlapping
    evaluations share one set of patches. Off when
    ``DEEPEVAL_AUTO_TRACE`` is false.
    """
    global _automatic_users
    if get_settings().DEEPEVAL_AUTO_TRACE is False:
        return lambda: None
    if not ensure_confident_trace():
        return lambda: None
    from confident_trace.integrations import registry

    with _lock:
        if _runtime is None:
            return lambda: None
        generation = _automatic_generation
        _automatic_users += 1
        if _automatic_users == 1:
            for name in _automatic_instrumentations():
                if name not in _instrumented:
                    _automatic[name] = registry.instrument(_runtime, [name])
    stopped = False

    def stop() -> None:
        nonlocal stopped
        global _automatic_users
        with _lock:
            if stopped or generation != _automatic_generation:
                return
            stopped = True
            _automatic_users -= 1
            if _automatic_users == 0:
                _stop_automatic()

    return stop


def _stop_automatic() -> None:
    """Turn off what automatic tracing turned on. Call with ``_lock`` held."""
    for name in list(_automatic):
        _undo(name, _automatic.pop(name))


def _undo(name: str, undos: List[Callable[[], None]]) -> None:
    for undo in reversed(undos):
        try:
            undo()
        except Exception:
            logger.debug("Couldn't stop tracing %s", name, exc_info=True)


def shutdown_confident_trace() -> None:
    """Stop confident-trace; ``ensure_confident_trace`` starts it again."""
    global _runtime, _bridge, _tracer, _automatic_users, _automatic_generation
    with _lock:
        _stop_automatic()
        _automatic_users = 0
        _automatic_generation += 1
        _detach()
        if _bridge is not None:
            _bridge.shutdown()
        if _runtime is not None:
            import confident_trace

            confident_trace.shutdown()
        _runtime = _bridge = _tracer = None
        _instrumented.clear()
        _scope_defaults.clear()


def set_trace_defaults(
    scope: str, values: Dict[str, Any], **attributes: Any
) -> None:
    """Start every span under instrumentation ``scope`` (or a scope it
    prefixes) with these trace fields and ``attributes``.

    ``update_current_trace(...)`` still overrides them.
    """
    _scope_defaults[scope] = {**trace_field_attributes(values), **attributes}


def flush_confident_trace(timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for confident-trace to export its spans."""
    if _runtime is None or not _runtime.active:
        return True
    import confident_trace

    return bool(confident_trace.flush(int(timeout * 1000)))


def tracer_provider() -> Optional[TracerProvider]:
    """The provider confident-trace runs on, once deepeval has started it."""
    return (
        _runtime.provider if _runtime is not None and _runtime.active else None
    )


def current_collected_span() -> Optional[BaseSpan]:
    """The placeholder for the current confident-trace span, if collected."""
    if _bridge is None:
        return None
    return _bridge.span_for(otel_trace.get_current_span())


def start_observed_span(
    name: str, span_type: str
) -> Tuple[Optional[Span], Optional[BaseSpan]]:
    """Start an ``@observe`` span under the current one, not made current.

    Returns the span and, when deepeval collects it, its placeholder; no span
    when confident-trace isn't running.
    """
    if _tracer is None and not ensure_confident_trace():
        return None, None
    span = _tracer.start_span(
        name, attributes={ConfidentAttr.SPAN_TYPE: span_type}
    )
    return span, _bridge.span_for(span)


def observed_context(span: OtelSpan) -> Context:
    """The current context with ``span`` current, and the trace's entry when no
    span opened under it is yet.

    confident-trace writes a trace's own fields onto its entry, so marking it
    keeps a confident-trace span inside ``@observe`` from claiming the trace.
    """
    ctx = otel_trace.set_span_in_context(span)
    try:
        from confident_trace._core.spans import _ENTRY
    except ImportError:
        return ctx
    if otel_context.get_value(_ENTRY) is None:
        ctx = otel_context.set_value(_ENTRY, span, ctx)
    return ctx


def resume_observed_context(ctx: Context) -> Context:
    """Use the live trace entry, or its current recording descendant."""
    try:
        from confident_trace._core.spans import _ENTRY
    except ImportError:
        return ctx
    entry = otel_context.get_value(_ENTRY, ctx)
    span = otel_trace.get_current_span(ctx)
    if entry is not None and not entry.is_recording() and span.is_recording():
        return otel_context.set_value(_ENTRY, span, ctx)
    return ctx


def export_on(span: OtelSpan, scope: str = "span", **values: Any) -> None:
    """Export span or trace ``values`` on ``span``, if confident-trace exports it."""
    with otel_trace.use_span(span, end_on_exit=False):
        if scope == "trace":
            update_exported_trace(**values)
        else:
            update_exported_span(**values)


def exports(span: OtelSpan, attribute: str) -> bool:
    """Whether ``span`` already carries ``attribute``."""
    return attribute in (getattr(span, "attributes", None) or {})


def is_exported(span: Optional[OtelSpan]) -> bool:
    """Whether confident-trace will export the open ``span``."""
    return (
        span is not None and _bridge is not None and _bridge.is_exported(span)
    )


def open_collected_spans(trace_uuid: str) -> int:
    """How many collected spans of the deepeval trace are still open."""
    return _bridge.open_spans(trace_uuid) if _bridge is not None else 0


def finish_observed_trace(trace_uuid: str) -> None:
    """Finish a root observer after all its collected descendants close."""
    if _bridge is not None:
        _bridge.finish_observed_trace(trace_uuid)


def drop_current(whole_trace: bool) -> None:
    """Keep the current span, or its whole trace, out of the export."""
    drop_from_export(otel_trace.get_current_span(), whole_trace)


def exported_trace_context(**values: Any) -> ContextManager:
    """Trace fields every span that starts a trace in this scope exports."""
    fields = _exportable(values, _EXPORTED_TRACE_FIELDS)
    if not fields or not ensure_confident_trace():
        return nullcontext()
    import confident_trace

    try:
        return confident_trace.trace_context(**fields)
    except (TypeError, ValueError):
        logger.debug("confident-trace rejected trace fields", exc_info=True)
        return nullcontext()


def update_exported_span(**values: Any) -> None:
    """Send span updates to the current span, if confident-trace exports it.

    Only fields the platform reads travel; metric objects stay local.
    """
    span = otel_trace.get_current_span()
    if is_exported(span):
        import confident_trace

        _send(confident_trace.update_span, values, _EXPORTED_SPAN_FIELDS)
        span.set_attributes(_platform_span_attributes(values))


def update_exported_trace(**values: Any) -> None:
    """Send trace updates to the current trace, if confident-trace exports it."""
    span = otel_trace.get_current_span()
    if not is_exported(span):
        return
    import confident_trace

    # A parent can finish while a streamed child is awaiting. The
    # parent's ended OpenTelemetry span cannot receive new fields.
    current = otel_context.get_current()
    live = resume_observed_context(current)
    token = otel_context.attach(live) if live is not current else None
    try:
        _send(confident_trace.update_trace, values, _EXPORTED_TRACE_FIELDS)
    finally:
        if token is not None:
            otel_context.detach(token)


def suppress_confident_trace() -> ContextManager:
    """A scope that keeps deepeval's own model calls out of user traces.

    ``CONFIDENT_TRACE_INTERNAL`` opts back in, as it does for ``@observe``.
    """
    if (
        _runtime is None
        or not _runtime.active
        or get_settings().CONFIDENT_TRACE_INTERNAL
    ):
        return nullcontext()
    import confident_trace

    return confident_trace.suppress_tracing()


_CONTENT_FIELDS = (
    "input",
    "output",
    "metadata",
    "retrieval_context",
    "context",
    "expected_output",
    "tools_called",
    "expected_tools",
)
_EXPORTED_SPAN_FIELDS = frozenset(
    (
        *_CONTENT_FIELDS,
        "name",
        "model",
        "provider",
        "input_token_count",
        "output_token_count",
        "cost_per_input_token",
        "cost_per_output_token",
    )
)
_EXPORTED_TRACE_FIELDS = frozenset(
    (
        *_CONTENT_FIELDS,
        "name",
        "tags",
        "thread_id",
    )
)
_TOOL_FIELDS = ("tools_called", "expected_tools")
_COUNT_FIELDS = ("input_token_count", "output_token_count")


# Span fields the platform reads under deepeval's own attributes, which
# confident-trace has none for.
_PLATFORM_SPAN_ATTRIBUTES = {
    "available_tools": ConfidentAttr.AGENT_AVAILABLE_TOOLS,
    "agent_handoffs": ConfidentAttr.AGENT_AGENT_HANDOFFS,
    "description": ConfidentAttr.TOOL_DESCRIPTION,
    "embedder": ConfidentAttr.RETRIEVER_EMBEDDER,
    "top_k": ConfidentAttr.RETRIEVER_TOP_K,
    "chunk_size": ConfidentAttr.RETRIEVER_CHUNK_SIZE,
    "integration": ConfidentAttr.SPAN_INTEGRATION,
}


def _platform_span_attributes(values: Dict[str, Any]) -> Dict[str, Any]:
    attributes: Dict[str, Any] = {}
    for key, attribute in _PLATFORM_SPAN_ATTRIBUTES.items():
        value = values.get(key)
        if isinstance(value, (list, tuple)):
            attributes[attribute] = [str(item) for item in value]
        elif isinstance(value, (str, int)) and not isinstance(value, bool):
            attributes[attribute] = value
    return attributes


def _exportable(
    values: Dict[str, Any], accepted: FrozenSet[str]
) -> Dict[str, Any]:
    """``values`` as confident-trace takes them, limited to ``accepted``."""
    values = dict(values)
    test_case = values.pop("test_case", None)
    if test_case is not None:
        values.update(
            input=test_case.input,
            output=test_case.actual_output,
            expected_output=test_case.expected_output,
            retrieval_context=test_case.retrieval_context,
            context=test_case.context,
            tools_called=test_case.tools_called,
            expected_tools=test_case.expected_tools,
        )
    fields = {}
    for key, value in values.items():
        if key not in accepted or value is None:
            continue
        if key in _TOOL_FIELDS:
            value = [call.model_dump(exclude_none=True) for call in value]
        elif key in _COUNT_FIELDS:
            value = int(value)
        elif key in _CONTENT_FIELDS:
            value = make_json_serializable(value)
        fields[key] = value
    return fields


def _send(
    update: Callable[..., None],
    values: Dict[str, Any],
    accepted: FrozenSet[str],
) -> None:
    fields = _exportable(values, accepted)
    if not fields:
        return
    try:
        update(**fields)
    except (TypeError, ValueError):
        # confident-trace rejects values it can't carry; user code goes on.
        logger.debug("confident-trace rejected an update", exc_info=True)


class _ScopeDefaults(SpanProcessor):
    """Stamps each span with its scope's defaults that it doesn't set."""

    def on_start(self, span: Span, parent_context=None) -> None:
        scope = span.instrumentation_scope
        if scope is None or not _scope_defaults:
            return
        present = span.attributes or {}
        for prefix, defaults in _scope_defaults.items():
            if scope.name == prefix or scope.name.startswith(f"{prefix}."):
                span.set_attributes(
                    {
                        key: value
                        for key, value in defaults.items()
                        if key not in present
                    }
                )


class _Joined(SpanProcessor):
    """deepeval's processors on the application's provider.

    They never fail the application's spans, the application shutting its
    provider down doesn't stop deepeval's tracing, and deepeval detaches them
    when it shuts down, since OpenTelemetry can't remove a span processor.
    """

    def __init__(self, processors: Sequence[SpanProcessor]):
        self._processors = tuple(processors)

    def on_start(self, span: Span, parent_context=None) -> None:
        for processor in self._processors:
            try:
                processor.on_start(span, parent_context=parent_context)
            except Exception:
                logger.debug("Span processor failed", exc_info=True)

    def on_end(self, span: ReadableSpan) -> None:
        for processor in self._processors:
            try:
                processor.on_end(span)
            except Exception:
                logger.debug("Span processor failed", exc_info=True)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        flushed = [p.force_flush(timeout_millis) for p in self._processors]
        return all(flushed)

    def shutdown(self) -> None:
        pass

    def detach(self) -> None:
        self._processors = ()


class ConfidentOtlpExporter(SpanExporter):
    """OTLP export to Confident AI under the API key resolved at export time.

    Resolving per export lets a key set after start-up, such as by
    ``deepeval login``, take effect. Nothing is sent while tracing is off or
    without a key.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._exporters: Dict[str, SpanExporter] = {}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not tracing_enabled() or not trace_manager.tracing_enabled:
            return SpanExportResult.SUCCESS
        api_key = get_confident_api_key()
        if not api_key:
            return SpanExportResult.SUCCESS
        return self._exporter_for(api_key).export(spans)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def shutdown(self) -> None:
        with self._lock:
            for exporter in self._exporters.values():
                exporter.shutdown()
            self._exporters.clear()

    def _exporter_for(self, api_key: str) -> SpanExporter:
        from opentelemetry.exporter.otlp.proto.http import Compression
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        with self._lock:
            if api_key not in self._exporters:
                self._exporters[api_key] = OTLPSpanExporter(
                    endpoint=otlp_traces_endpoint(),
                    headers={"x-confident-api-key": api_key},
                    compression=Compression.Gzip,
                )
            return self._exporters[api_key]
