"""bencheval's Google ADK integration, built on confident-trace.

confident-trace reads the telemetry ADK emits once bencheval starts it with the
``google_adk`` instrumentation.
"""

from typing import List, Optional

from bencheval.telemetry import capture_tracing_integration
from bencheval.tracing.integrations import Integration
from bencheval.tracing.otel.adapters.google_adk import SCOPE
from bencheval.tracing.otel.setup import (
    ensure_confident_trace,
    set_trace_defaults,
)


def instrument_google_adk(
    # Deprecated, ignored: a Confident AI platform setting. Don't build on it.
    api_key: Optional[str] = None,
    name: Optional[str] = None,
    thread_id: Optional[str] = None,
    # Deprecated, ignored: a Confident AI platform setting. Don't build on it.
    user_id: Optional[str] = None,
    metadata: Optional[dict] = None,
    tags: Optional[List[str]] = None,
    environment: Optional[str] = None,
    # Deprecated, ignored: Confident AI platform settings. Don't build on them.
    metric_collection: Optional[str] = None,
    test_case_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> None:
    """Trace Google ADK agents for bencheval.

    The kwargs are defaults for every trace; ``update_current_trace(...)``
    overrides them at runtime. Span fields are set at the call site with
    ``update_current_span(...)`` or ``next_*_span(...)``.
    """
    with capture_tracing_integration(Integration.GOOGLE_ADK):
        ensure_confident_trace(("google_adk",), global_provider=True)
        set_trace_defaults(SCOPE, dict(locals()))
