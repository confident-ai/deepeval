"""Model Context Protocol clients and servers.

confident-trace labels the MCP SDK's own spans (``mcp`` 2.x) and records
spans for the SDKs that have none. Both carry ``mcp.method.name``; a
``tools/call`` request is a tool call whichever side recorded it.
"""

from typing import Any, Dict, Optional

from opentelemetry.sdk.trace import ReadableSpan

from deepeval.tracing.integrations import Integration
from deepeval.tracing.otel.adapters.base import Adapter
from deepeval.tracing.otel.attribute_values import attr_string
from deepeval.tracing.types import SpanType

METHOD_NAME = "mcp.method.name"
RESOURCE_URI = "mcp.resource.uri"
_TOOLS_CALL = "tools/call"


class MCPAdapter(Adapter):
    integration = Integration.MCP.value

    def detect(self, span: ReadableSpan) -> bool:
        return attr_string(span.attributes or {}, METHOD_NAME) is not None

    def start_span_type(self, span: ReadableSpan) -> Optional[str]:
        return self.span_type(span)

    def span_type(self, span: ReadableSpan) -> Optional[str]:
        method = attr_string(span.attributes or {}, METHOD_NAME)
        return "tool" if method == _TOOLS_CALL else "base"

    def span_fields(
        self, span: ReadableSpan, span_type: Optional[SpanType]
    ) -> Dict[str, Any]:
        if span_type is not None:
            return {}
        return {"input": attr_string(span.attributes or {}, RESOURCE_URI)}
