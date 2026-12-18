"""Read-only Streamable HTTP MCP discovery example against a public zero-auth server.

Demonstrates JSON-RPC 2.0 Streamable HTTP (`initialize` + paginated `tools/list`)
against the hosted public `battle.training` MCP server without requiring an API key,
filtering strictly to read-only arena scouting tools.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
PROTOCOL_VERSION = "2025-03-26"
READ_ONLY_SCOUTING_TOOLS = frozenset({
    "list_ladders",
    "get_ladder",
    "get_rules",
    "get_bot",
    "get_standings",
})


class StreamableHttpMcpError(RuntimeError):
    """Raised when a Streamable HTTP MCP handshake or tool listing fails."""


def _decode_mcp_frame(raw_body: str, content_type: str) -> dict[str, Any]:
    if "text/event-stream" in content_type.lower():
        for block in raw_body.split("\n\n"):
            data_lines = [
                line[5:].lstrip()
                for line in block.splitlines()
                if line.startswith("data:")
            ]
            payload = "\n".join(data_lines).strip()
            if not payload:
                continue
            parsed = json.loads(payload)
            if isinstance(parsed, dict):
                return parsed
        raise StreamableHttpMcpError("SSE stream contained no JSON-RPC data payload")
    parsed = json.loads(raw_body)
    if not isinstance(parsed, dict):
        raise StreamableHttpMcpError("MCP response root must be a JSON object")
    return parsed


def post_jsonrpc(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 15.0,
    session_id: str | None = None,
    protocol_version: str | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    if timeout <= 0:
        raise ValueError("timeout must be > 0")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "mcp-streamable-http-scouting-example/1.0",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    if protocol_version:
        headers["MCP-Protocol-Version"] = protocol_version
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read().decode("utf-8")
            ctype = resp_headers.get("content-type", "application/json")
            if not body.strip():
                return {}, resp_headers
            return _decode_mcp_frame(body, ctype), resp_headers
    except urllib.error.URLError as exc:
        raise StreamableHttpMcpError(f"MCP transport error: {exc}") from exc


def discover_readonly_scouting_tools(
    url: str = DEFAULT_MCP_URL,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    init_resp, init_hdrs = post_jsonrpc(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "readonly-mcp-scout", "version": "1.0.0"},
            },
        },
        timeout=timeout,
    )
    if "error" in init_resp:
        raise StreamableHttpMcpError(f"initialize failed: {init_resp['error']}")
    result = init_resp.get("result") or {}
    negotiated = str(result.get("protocolVersion") or PROTOCOL_VERSION)
    session_id = init_hdrs.get("mcp-session-id")

    all_tools: list[dict[str, Any]] = []
    seen_cursors: set[str] = set()
    cursor: str | None = None
    req_id = 2
    while True:
        params: dict[str, Any] = {"cursor": cursor} if cursor else {}
        page_resp, _ = post_jsonrpc(
            url,
            {"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": params},
            timeout=timeout,
            session_id=session_id,
            protocol_version=negotiated,
        )
        req_id += 1
        if "error" in page_resp:
            raise StreamableHttpMcpError(f"tools/list failed: {page_resp['error']}")
        page_res = page_resp.get("result") or {}
        tools = page_res.get("tools") or []
        if isinstance(tools, list):
            all_tools.extend(t for t in tools if isinstance(t, dict))
        next_cursor = page_res.get("nextCursor")
        if not next_cursor or not isinstance(next_cursor, str):
            break
        if next_cursor in seen_cursors:
            raise StreamableHttpMcpError(f"Cycle detected in nextCursor: {next_cursor}")
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    scouting = [
        {"name": t.get("name"), "description": t.get("description", "")}
        for t in all_tools
        if t.get("name") in READ_ONLY_SCOUTING_TOOLS
    ]
    return {
        "endpoint": url,
        "protocol_version": negotiated,
        "total_remote_tools": len(all_tools),
        "readonly_scouting_tools": scouting,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Discover read-only Streamable HTTP MCP tools.")
    parser.add_argument("--url", default=DEFAULT_MCP_URL, help="Streamable HTTP MCP endpoint")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds")
    parser.add_argument("--live", action="store_true", help="Query the live remote MCP server")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        print("error: --timeout must be positive", file=sys.stderr)
        return 2
    if not args.live:
        print(json.dumps({
            "mode": "dry-run",
            "endpoint": args.url,
            "allowed_readonly_tools": sorted(READ_ONLY_SCOUTING_TOOLS),
        }, indent=2))
        return 0
    summary = discover_readonly_scouting_tools(args.url, timeout=args.timeout)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
