"""
Evaluate a web research agent that uses the WebRouter MCP server.

The agent (an OpenAI model with function calling) answers a question with the
tools of the WebRouter MCP server, launched locally over stdio. DeepEval then
scores the run with MCPUseMetric and ToolCorrectnessMetric.

WebRouter's `search` and `extract` tools work with no API key. The agent and
the DeepEval judge use OpenAI, so set OPENAI_API_KEY for the full run.

    pip install deepeval "webrouter>=0.17" mcp openai
    python evaluate.py
    python evaluate.py --dry-run   # no model and no key: runs a fixed search -> extract plan
"""

import argparse
import asyncio
import json
import os
import re
import shutil
from typing import List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

from deepeval import evaluate
from deepeval.metrics import MCPUseMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, MCPServer, MCPToolCall, ToolCall

QUESTION = (
    "What does Python's pathlib.Path.resolve() do when strict is False and "
    "the path does not exist? Cite the official documentation page you used."
)
AGENT_MODEL = "gpt-4.1-mini"
# The web tools the agent gets; the server also lists helpers such as fetch_raw.
AGENT_TOOLS = ("search", "extract")
MAX_TURNS = 4
# Tool results go into the judge prompt; keep a short excerpt of each one.
RESULT_EXCERPT_CHARS = 2000


def server_parameters() -> StdioServerParameters:
    command = shutil.which("web-router-mcp")
    if command is None:
        raise SystemExit(
            "web-router-mcp not found. Install it with: pip install 'webrouter>=0.17'"
        )
    # Only PATH and HOME reach the server, so it does not see OPENAI_API_KEY or
    # other keys from this process. It still reads a .env in its working
    # directory or user config directory, if one exists.
    env = {
        key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ
    }
    return StdioServerParameters(command=command, args=[], env=env)


def tool_schema(tool) -> dict:
    # mcp 1.x names it inputSchema, mcp 2.x input_schema.
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema")


def result_text(result) -> str:
    parts = [getattr(block, "text", "") for block in result.content]
    return "\n".join(part for part in parts if part)


async def call_tool(
    session: ClientSession, name: str, args: dict, calls: List[MCPToolCall]
) -> str:
    result = await session.call_tool(name, args)
    text = result_text(result)
    excerpt = CallToolResult(
        content=[TextContent(type="text", text=text[:RESULT_EXCERPT_CHARS])]
    )
    calls.append(MCPToolCall(name=name, args=args, result=excerpt))
    return text


async def run_agent(session: ClientSession, tools, calls) -> str:
    from openai import OpenAI

    client = OpenAI()
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool_schema(tool),
            },
        }
        for tool in tools
    ]
    messages = [
        {
            "role": "system",
            "content": "Answer with the web tools: search first, then extract "
            "the most relevant official page before answering.",
        },
        {"role": "user", "content": QUESTION},
    ]
    for _ in range(MAX_TURNS):
        response = client.chat.completions.create(
            model=AGENT_MODEL, messages=messages, tools=openai_tools
        )
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content or ""
        messages.append(message)
        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments or "{}")
            text = await call_tool(
                session, tool_call.function.name, args, calls
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": text[:8000],
                }
            )
    return "Stopped after the maximum number of tool turns."


async def run_fixed_plan(session: ClientSession, calls) -> str:
    """Search the Python docs, then read the first result. No model involved."""
    results = await call_tool(
        session,
        "search",
        {
            "query": "pathlib Path.resolve strict",
            "include_domains": ["docs.python.org"],
            "max_results": 5,
        },
        calls,
    )
    urls = re.findall(r"https://docs\.python\.org/[^\s)\]\"'>]+", results)
    url = urls[0] if urls else "https://docs.python.org/3/library/pathlib.html"
    page = await call_tool(session, "extract", {"urls": [url]}, calls)
    return f"Read {url} ({len(page)} characters)."


async def build_test_case(dry_run: bool) -> LLMTestCase:
    calls: List[MCPToolCall] = []
    async with stdio_client(server_parameters()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = (await session.list_tools()).tools
            tools = [tool for tool in listed if tool.name in AGENT_TOOLS]
            if dry_run:
                answer = await run_fixed_plan(session, calls)
            else:
                answer = await run_agent(session, tools, calls)

    return LLMTestCase(
        input=QUESTION,
        actual_output=answer,
        mcp_servers=[
            MCPServer(
                server_name="webrouter",
                transport="stdio",
                available_tools=tools,
            )
        ],
        mcp_tools_called=calls,
        tools_called=[
            ToolCall(name=c.name, input_parameters=c.args) for c in calls
        ],
        expected_tools=[ToolCall(name="search"), ToolCall(name="extract")],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fixed search -> extract plan and print the test case without scoring it.",
    )
    args = parser.parse_args()

    test_case = asyncio.run(build_test_case(args.dry_run))
    for call in test_case.mcp_tools_called:
        print(f"{call.name}({json.dumps(call.args)})")
    print(f"\nAnswer:\n{test_case.actual_output}\n")
    if args.dry_run:
        return

    evaluate(
        test_cases=[test_case],
        metrics=[
            MCPUseMetric(threshold=0.5),
            ToolCorrectnessMetric(threshold=1.0, should_consider_ordering=True),
        ],
    )


if __name__ == "__main__":
    main()
