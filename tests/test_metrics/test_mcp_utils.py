from types import SimpleNamespace

import pytest

from deepeval.metrics.mcp.utils import turn_mcp_interaction_text
from deepeval.test_case import MCPToolCall


def _turn_with_result(result):
    call = MCPToolCall(
        name="get_weather",
        args={"city": "Paris"},
        result=result,
    )
    return SimpleNamespace(
        _mcp_tool_calls=[call],
        mcp_resources_called=None,
        mcp_prompts_called=None,
    )


def test_turn_mcp_interaction_text_reads_structured_content():
    result = SimpleNamespace(
        content=[],
        structured_content={"result": "sunny"},
    )

    text = turn_mcp_interaction_text(_turn_with_result(result))

    assert "sunny" in text


@pytest.mark.parametrize(
    "error_key,structured_key",
    [("is_error", "structured_content"), ("isError", "structuredContent")],
)
def test_tool_error_is_distinct_from_success_with_the_same_result(
    error_key, structured_key
):
    def render(failed):
        result = SimpleNamespace(
            content=[SimpleNamespace(text="No rows")],
            **{error_key: failed, structured_key: {"result": []}},
        )
        return turn_mcp_interaction_text(_turn_with_result(result))

    assert "Result: \n[]\n</Tool Called>" in render(False)
    assert "MCP tool error" in render(True)
    assert "No rows" in render(True)


def test_mcp_error_keeps_structured_details_and_text_without_metadata():
    result = SimpleNamespace(
        is_error=True,
        structured_content={"result": [], "code": "TIMEOUT"},
        content=[{"type": "text", "text": "Query timed out"}],
        meta={"internal": "do not render"},
    )
    text = turn_mcp_interaction_text(_turn_with_result(result))

    assert "TIMEOUT" in text
    assert "Query timed out" in text
    assert "do not render" not in text


def test_mcp_text_only_error_is_marked_once():
    result = SimpleNamespace(isError=True, content=[{"text": "Unavailable"}])
    text = turn_mcp_interaction_text(_turn_with_result(result))
    assert "MCP tool error" in text
    assert text.count("Unavailable") == 1


def test_mcp_empty_error_does_not_dump_the_entire_result():
    result = SimpleNamespace(is_error=True, content=[], meta="private")
    text = turn_mcp_interaction_text(_turn_with_result(result))
    assert "MCP tool error" in text
    assert "private" not in text


def test_turn_mcp_interaction_text_reads_legacy_structured_content():
    result = SimpleNamespace(
        content=[],
        structuredContent={"result": "sunny"},
    )

    text = turn_mcp_interaction_text(_turn_with_result(result))

    assert "sunny" in text


def test_turn_mcp_interaction_text_falls_back_to_content_text():
    result = SimpleNamespace(
        content=[SimpleNamespace(text="sunny")],
        structured_content=None,
    )

    text = turn_mcp_interaction_text(_turn_with_result(result))

    assert "sunny" in text
