from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deepeval.confident.api import HttpMethods
from deepeval.prompt import Prompt
from deepeval.prompt.api import Tool, ToolMode


@pytest.fixture
def prompt_api(monkeypatch):
    posted = []

    def send_request(method, body=None, **kwargs):
        if method == HttpMethods.POST:
            posted.append(body)
            return {"promptId": "prompt-id"}, "https://example.invalid/prompt"
        return {
            "commits": [
                {"id": "commit-id", "hash": "new-hash", "message": "test"}
            ]
        }, None

    api = SimpleNamespace(send_request=Mock(side_effect=send_request))
    monkeypatch.setattr("deepeval.prompt.prompt.Api", lambda **kwargs: api)
    return api, posted


def tool(name):
    return Tool(
        name=name,
        description=name,
        mode=ToolMode.STRICT,
        structured_schema=None,
    )


@pytest.mark.parametrize(
    "selection", ["omitted", "none", "empty", "replacement"]
)
def test_push_honors_tool_overrides_and_keeps_them_for_later_pushes(
    prompt_api, selection
):
    _, posted = prompt_api
    prompt = Prompt(alias="example", text_template="stored")
    original = [tool("search")]
    prompt.tools = original
    if selection == "empty":
        expected = []
    elif selection == "replacement":
        expected = [tool("lookup")]
    else:
        expected = original

    if selection == "omitted":
        prompt.push(_verbose=False)
    else:
        prompt.push(
            tools=None if selection == "none" else expected, _verbose=False
        )

    assert [item["name"] for item in posted[0]["tools"]] == [
        item.name for item in expected
    ]
    assert prompt.tools == expected
    assert prompt.text_template == "stored"

    prompt.push(text="updated", _verbose=False)
    assert [item["name"] for item in posted[1]["tools"]] == [
        item.name for item in expected
    ]
    assert prompt.tools == expected


def test_push_without_any_tools_keeps_the_field_unspecified(prompt_api):
    _, posted = prompt_api
    prompt = Prompt(alias="example", text_template="stored")

    prompt.push(_verbose=False)

    assert "tools" not in posted[0]
    assert prompt.tools is None


def test_failed_clear_does_not_change_local_prompt_state(prompt_api):
    api, _ = prompt_api
    prompt = Prompt(alias="example", text_template="stored")
    original = [tool("search")]
    prompt.tools = original
    prompt.hash = "original-hash"
    api.send_request.side_effect = RuntimeError("request failed")

    with pytest.raises(RuntimeError, match="request failed"):
        prompt.push(tools=[], _verbose=False)

    assert api.send_request.call_args.kwargs["body"]["tools"] == []
    assert prompt.tools is original
    assert prompt.hash == "original-hash"
    assert prompt.text_template == "stored"
