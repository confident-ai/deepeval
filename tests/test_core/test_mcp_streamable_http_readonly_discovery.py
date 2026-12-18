"""Offline unit tests for the read-only Streamable HTTP MCP discovery example."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest import mock


def _load_example():
    target = Path(__file__).resolve().parents[2] / "examples/mcp_evaluation/mcp_streamable_http_readonly_discovery.py"
    spec = importlib.util.spec_from_file_location("streamable_http_mcp_scout", target)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeHttpResponse:
    def __init__(self, body: str, headers: dict[str, str] | None = None) -> None:
        self._raw = io.BytesIO(body.encode("utf-8"))
        self.headers = headers or {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._raw.read()

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class StreamableHttpDiscoveryTests(unittest.TestCase):
    def test_paginated_discovery_filters_to_readonly_tools_and_skips_empty_sse(self) -> None:
        mod = _load_example()
        sse_init = (
            "id: prime-1\ndata: \n\n"
            + "id: msg-1\ndata: "
            + json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26"}})
            + "\n\n"
        )
        page1 = json.dumps({
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "tools": [
                    {"name": "list_ladders", "description": "List active ladders"},
                    {"name": "upload_version", "description": "Mutating upload tool"},
                ],
                "nextCursor": "page-2",
            },
        })
        page2 = json.dumps({
            "jsonrpc": "2.0",
            "id": 3,
            "result": {
                "tools": [
                    {"name": "get_ladder", "description": "Inspect one ladder"},
                    {"name": "get_rules", "description": "Fetch theater rules"},
                ]
            },
        })
        responses = [
            _FakeHttpResponse(sse_init, {"Content-Type": "text/event-stream", "Mcp-Session-Id": "sess-42"}),
            _FakeHttpResponse(page1),
            _FakeHttpResponse(page2),
        ]
        seen_headers: list[dict[str, str]] = []

        def fake_urlopen(req, timeout=15.0):
            seen_headers.append({k.lower(): v for k, v in req.header_items()})
            return responses.pop(0)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            summary = mod.discover_readonly_scouting_tools()

        self.assertEqual(summary["total_remote_tools"], 4)
        names = [t["name"] for t in summary["readonly_scouting_tools"]]
        self.assertEqual(names, ["list_ladders", "get_ladder", "get_rules"])
        self.assertEqual(seen_headers[1].get("mcp-session-id"), "sess-42")
        self.assertEqual(seen_headers[1].get("mcp-protocol-version"), "2025-03-26")

    def test_cli_rejects_non_positive_timeout(self) -> None:
        mod = _load_example()
        self.assertEqual(mod.main(["--timeout", "0"]), 2)


if __name__ == "__main__":
    unittest.main()
