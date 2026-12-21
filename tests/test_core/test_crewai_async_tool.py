import asyncio
import importlib
import importlib.util
import inspect
import sys
import types

import pytest


@pytest.fixture
def crewai_tool(monkeypatch):
    if importlib.util.find_spec("crewai") is None:
        crewai = types.ModuleType("crewai")
        crewai.Agent = type("Agent", (), {})
        crewai.Crew = type("Crew", (), {})
        crewai.LLM = type("LLM", (), {})
        crewai_tools = types.ModuleType("crewai.tools")
        crewai_tools.tool = lambda *args, **kwargs: None
        crewai.tools = crewai_tools
        monkeypatch.setitem(sys.modules, "crewai", crewai)
        monkeypatch.setitem(sys.modules, "crewai.tools", crewai_tools)

    module = importlib.import_module("deepeval.integrations.crewai.tool")
    calls = []
    monkeypatch.setattr(
        module, "crewai_tool", lambda name, **kwargs: lambda func: func
    )
    monkeypatch.setattr(
        module, "update_current_span", lambda **kwargs: calls.append(kwargs)
    )
    return module.tool, calls


def _decorate(tool, form, metric, fn):
    if form == "bare":
        return tool(fn)
    if form == "named":
        return tool("fetch", metric=metric)(fn)
    return tool(result_as_answer=True, metric=metric)(fn)


@pytest.mark.parametrize("form", ["bare", "named", "kwargs"])
def test_async_tool_stays_async_and_sets_metrics_when_awaited(
    crewai_tool, form
):
    tool, calls = crewai_tool
    metric = object() if form != "bare" else None

    async def fetch(x):
        await asyncio.sleep(0)
        return x + 1

    wrapped = _decorate(tool, form, metric, fetch)

    assert inspect.iscoroutinefunction(wrapped)
    coro = wrapped(1)
    assert calls == []
    assert asyncio.run(coro) == 2
    assert calls == [{"metrics": metric}]


def test_sync_tool_stays_sync(crewai_tool):
    tool, calls = crewai_tool

    def fetch(x):
        return x + 1

    wrapped = tool(fetch)

    assert not inspect.iscoroutinefunction(wrapped)
    assert wrapped(1) == 2
    assert calls == [{"metrics": None}]
