"""deepeval's Model Context Protocol integration, built on confident-trace.

``mcp`` 2.x traces itself on the global provider and confident-trace labels
those spans; for 1.x confident-trace records the client and server spans and
passes trace context in ``params._meta``.
"""

from deepeval.telemetry import capture_tracing_integration
from deepeval.tracing.integrations import Integration
from deepeval.tracing.otel.setup import ensure_confident_trace


def instrument_mcp() -> None:
    """Trace MCP clients and servers in this process for deepeval."""
    with capture_tracing_integration(Integration.MCP):
        ensure_confident_trace(("mcp",), global_provider=True)
