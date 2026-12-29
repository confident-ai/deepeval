"""deepeval's MCP integration: the adapter on spans shaped like the MCP SDK's,
and a real client and server traced through confident-trace."""

import asyncio
from importlib.metadata import version

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext

pytest.importorskip("confident_trace")
pytest.importorskip("mcp")

from deepeval.integrations.mcp import instrument_mcp  # noqa: E402
from deepeval.tracing.otel.converter import (  # noqa: E402
    convert_span,
    is_ai_span,
)
from deepeval.tracing.types import BaseSpan, ToolSpan  # noqa: E402

from tests.test_integrations.utils import walk_spans  # noqa: E402

MCP_MAJOR = int(version("mcp").split(".")[0])


def mcp_span(attributes, name="MCP send"):
    return ReadableSpan(
        name=name,
        context=SpanContext(trace_id=1, span_id=2, is_remote=False),
        attributes=attributes,
        start_time=1_000,
        end_time=2_000,
    )


def test_a_native_client_tool_call_is_a_tool_span():
    span = mcp_span(
        {"mcp.method.name": "tools/call", "jsonrpc.request.id": "1"},
        name="MCP send tools/call get_weather",
    )
    assert is_ai_span(span)
    converted = convert_span(span).span
    assert type(converted) is ToolSpan
    assert converted.integration == "MCP"


@pytest.mark.parametrize("method", ["initialize", "tools/list", "prompts/get"])
def test_other_methods_are_base_spans(method):
    converted = convert_span(mcp_span({"mcp.method.name": method})).span
    assert type(converted) is BaseSpan
    assert converted.integration == "MCP"


def test_a_resource_read_takes_its_uri_as_input():
    converted = convert_span(
        mcp_span(
            {
                "mcp.method.name": "resources/read",
                "mcp.resource.uri": "weather://report",
            }
        )
    ).span
    assert converted.input == "weather://report"


def test_a_label_confident_trace_set_is_kept():
    converted = convert_span(
        mcp_span(
            {
                "mcp.method.name": "tools/call",
                "confident.span.integration": "MCP",
                "confident.span.type": "tool",
            }
        )
    ).span
    assert (type(converted), converted.integration) == (ToolSpan, "MCP")


def test_spans_without_mcp_attributes_are_not_claimed():
    assert not is_ai_span(mcp_span({"rpc.system": "jsonrpc"}))


async def call_tool():
    if MCP_MAJOR >= 2:
        from mcp import Client
        from mcp.client._memory import InMemoryTransport
        from mcp.server.mcpserver import MCPServer

        server = MCPServer("weather")
        server.tool()(get_weather)
        async with Client(InMemoryTransport(server)) as client:
            await client.call_tool("get_weather", {"city": "Seattle"})
        return
    from mcp.server.fastmcp import FastMCP
    from mcp.shared.memory import create_connected_server_and_client_session

    server = FastMCP("weather")
    server.tool()(get_weather)
    async with create_connected_server_and_client_session(
        server._mcp_server
    ) as client:
        await client.call_tool("get_weather", {"city": "Seattle"})


def get_weather(city: str) -> str:
    return f"Rainy in {city}"


def test_a_real_tool_call_is_traced(exporter, async_evaluation):
    instrument_mcp()

    asyncio.run(call_tool())

    (collected,) = [
        trace
        for trace in async_evaluation.traces_to_evaluate
        if any(
            isinstance(span, ToolSpan) for span in walk_spans(trace.root_spans)
        )
    ]
    spans = list(walk_spans(collected.root_spans))
    assert len(spans) == 2
    assert all(
        (type(span), span.integration) == (ToolSpan, "MCP") for span in spans
    )
    # The server joins the client's trace through params._meta.
    assert {span.trace_uuid for span in spans} == {collected.uuid}
    server = next(span for span in spans if span.input is not None)
    assert server.input == {"city": "Seattle"}
    assert "Rainy in Seattle" in str(server.output)
