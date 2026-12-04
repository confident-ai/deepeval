import asyncio
import inspect
from unittest.mock import patch

import pytest

pytest.importorskip("langchain_core")


@pytest.fixture
def tool_decorator(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    with patch("deepeval.tracing.otel.setup.ensure_confident_trace"):
        from deepeval.integrations.langchain import tool
    return tool


async def invoke(tool, inputs):
    result = await tool.ainvoke(inputs)
    if inspect.iscoroutine(result):
        result.close()
    return result


@pytest.mark.parametrize("name", [None, "sum_values"])
def test_async_tool_ainvoke_awaits_the_original_function(tool_decorator, name):
    async def add(a: int, b: int) -> int:
        """Add two integers."""
        await asyncio.sleep(0)
        return a + b

    decorator = tool_decorator(name) if name else tool_decorator()
    tool = decorator(add)

    assert asyncio.run(invoke(tool, {"a": 1, "b": 2})) == 3
    assert tool.coroutine is not None
    assert set(tool.args) == {"a", "b"}


@pytest.mark.parametrize("name", [None, "failing_tool"])
def test_async_tool_ainvoke_propagates_body_errors(tool_decorator, name):
    async def fail(value: str) -> str:
        """Raise an error from the asynchronous body."""
        await asyncio.sleep(0)
        raise ValueError("tool body failed")

    decorator = tool_decorator(name) if name else tool_decorator()
    tool = decorator(fail)

    with pytest.raises(ValueError, match="tool body failed"):
        asyncio.run(invoke(tool, {"value": "input"}))


@pytest.mark.parametrize("name", [None, "sync_sum"])
def test_sync_tools_remain_sync_and_async_invocable(tool_decorator, name):
    def add(a: int, b: int) -> int:
        """Add two integers synchronously."""
        return a + b

    decorator = tool_decorator(name) if name else tool_decorator()
    tool = decorator(add)

    assert tool.invoke({"a": 1, "b": 2}) == 3
    assert asyncio.run(invoke(tool, {"a": 1, "b": 2})) == 3
    assert tool.coroutine is None
