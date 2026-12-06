"""Collect OpenInference instrumentors' spans for bencheval.

Any ``openinference-instrumentation-*`` instrumentor traces on the global
tracer provider: confident-trace's provider unless the application set its
own, which bencheval then joins.
"""

from typing import List, Optional

from bencheval.telemetry import capture_tracing_integration
from bencheval.tracing.integrations import Integration
from bencheval.tracing.otel.adapters.openinference import SCOPE
from bencheval.tracing.otel.attributes import ConfidentAttr
from bencheval.tracing.otel.setup import (
    ensure_confident_trace,
    set_trace_defaults,
)


def instrument_openinference(
    # Deprecated, ignored: a Confident AI platform setting. Don't build on it.
    api_key: Optional[str] = None,
    name: Optional[str] = None,
    thread_id: Optional[str] = None,
    # Deprecated, ignored: a Confident AI platform setting. Don't build on it.
    user_id: Optional[str] = None,
    metadata: Optional[dict] = None,
    tags: Optional[List[str]] = None,
    environment: Optional[str] = None,
    # Deprecated, ignored: metric_collection, test_case_id and turn_id are
    # Confident AI platform settings. Don't build on them.
    metric_collection: Optional[str] = None,
    test_case_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    integration: Optional[str] = None,
) -> None:
    """Trace whatever OpenInference instrumentors run for bencheval.

    Pair it with an instrumentor, e.g. ``OpenAIInstrumentor().instrument()``.
    The kwargs are defaults for every trace; ``update_current_trace(...)``
    overrides them at runtime. Span fields are set at the call site with
    ``update_current_span(...)`` or ``next_*_span(...)``. ``integration``
    labels the spans.
    """
    with capture_tracing_integration(Integration.OPEN_INFERENCE):
        ensure_confident_trace(global_provider=True)
        label = (
            {ConfidentAttr.SPAN_INTEGRATION: integration} if integration else {}
        )
        set_trace_defaults(SCOPE, dict(locals()), **label)
