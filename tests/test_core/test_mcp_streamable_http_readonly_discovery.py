"""Offline unit tests for the read-only Streamable HTTP MCP discovery example."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest


def _load_example_module() -> Any:
    repo_root = Path(__file__).resolve()
    while (
        not (repo_root / "pyproject.toml").exists()
        and repo_root.parent != repo_root
    ):
        repo_root = repo_root.parent
    mod_path = repo_root.joinpath(
        "examples",
        "mcp_evaluation",
        "mcp_streamable_http_readonly_discovery.py",
    )
    spec = importlib.util.spec_from_file_location(
        "mcp_readonly_discovery_example", mod_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _crlf(*lines: str) -> str:
    return "\r\n".join(lines)


class _FakeHttpResponse:
    def __init__(
        self,
        body: str,
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._raw = body.encode("utf-8")
        self.headers: dict[str, str] = {"Content-Type": content_type}
        if extra_headers:
            self.headers.update(extra_headers)

    def read(self) -> bytes:
        return self._raw


def test_handshake_order_pagination_and_readonly_filter() -> None:
    mod = _load_example_module()
    observed_calls: list[tuple[dict[str, Any], dict[str, str]]] = []
    responses = [
        _FakeHttpResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {
                            "name": "battle-training-mcp",
                            "version": "1.2.0",
                        },
                    },
                }
            ),
            extra_headers={"Mcp-Session-Id": "sess-abc-123"},
        ),
        _FakeHttpResponse("", "application/json"),
        _FakeHttpResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {
                        "tools": [
                            {
                                "name": "list_ladders",
                                "description": "List public ladders",
                            },
                            {
                                "name": "register_agent",
                                "description": "Mutating registration",
                            },
                        ],
                        "nextCursor": "page-2",
                    },
                }
            )
        ),
        _FakeHttpResponse(
            _crlf(
                ": keep-alive",
                "",
                "event: message",
                'data: {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info"}}',
                "",
                "event: message",
                (
                    'data: {"jsonrpc": "2.0", "id": 3, "result": {"tools": ['
                    '{"name": "get_standings", "description": "Read standings", '
                    '"inputSchema": {"required": ["ladder_id"]}}, '
                    '{"name": "submit_bot", "description": "Mutating submit"}'
                    "]}}"
                ),
                "",
            ),
            "text/event-stream; charset=utf-8",
        ),
    ]

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> Any:
        assert timeout > 0
        payload = json.loads(req.data.decode("utf-8"))
        hdrs = {k.lower(): v for k, v in req.header_items()}
        observed_calls.append((payload, hdrs))
        return contextlib.nullcontext(responses.pop(0))

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        summary = mod.discover_readonly_scouting_tools()

    assert [c[0]["method"] for c in observed_calls] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/list",
    ]
    assert "id" not in observed_calls[1][0]
    assert observed_calls[1][1].get("mcp-session-id") == "sess-abc-123"
    assert observed_calls[2][1].get("mcp-session-id") == "sess-abc-123"
    assert summary["server_name"] == "battle-training-mcp"
    assert summary["total_tools_advertised"] == 4
    assert summary["read_only_count"] == 2
    assert [t["name"] for t in summary["read_only_tools"]] == [
        "list_ladders",
        "get_standings",
    ]
    assert summary["read_only_tools"][1]["required_inputs"] == ["ladder_id"]


def test_crlf_sse_skips_notifications_and_matches_id() -> None:
    mod = _load_example_module()
    raw_sse = _crlf(
        "event: message",
        'data: {"jsonrpc": "2.0", "method": "notifications/progress"}',
        "",
        "event: message",
        'data: {"jsonrpc": "2.0", "id": 99, "result": {"wrong": true}}',
        "",
        "event: message",
        'data: {"jsonrpc": "2.0", "id": 7, "result": {"tools": []}}',
        "",
    )
    decoded = mod._decode_mcp_frame(raw_sse, "text/event-stream", 7)
    assert decoded["id"] == 7
    assert decoded["result"] == {"tools": []}


def test_empty_request_body_and_jsonrpc_error_raise() -> None:
    mod = _load_example_module()
    with pytest.raises(mod.StreamableHttpMcpError, match="Empty HTTP body"):
        mod._decode_mcp_frame("   ", "application/json", 2)

    err_resp = _FakeHttpResponse(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        )
    )
    with (
        mock.patch(
            "urllib.request.urlopen",
            return_value=contextlib.nullcontext(err_resp),
        ),
        pytest.raises(mod.StreamableHttpMcpError, match="MCP JSON-RPC error"),
    ):
        mod.discover_readonly_scouting_tools()


def test_cli_json_output() -> None:
    mod = _load_example_module()
    responses = [
        _FakeHttpResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"serverInfo": {"name": "bt", "version": "1.0"}},
                }
            )
        ),
        _FakeHttpResponse(""),
        _FakeHttpResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {
                        "tools": [{"name": "get_rules", "description": "Rules"}]
                    },
                }
            )
        ),
    ]

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> Any:
        assert req is not None
        assert timeout > 0
        return contextlib.nullcontext(responses.pop(0))

    buf = io.StringIO()
    with (
        mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        contextlib.redirect_stdout(buf),
    ):
        rc = mod.main(["--json"])
    assert rc == 0
    parsed = json.loads(buf.getvalue())
    assert parsed["read_only_count"] == 1
    assert parsed["read_only_tools"][0]["name"] == "get_rules"
