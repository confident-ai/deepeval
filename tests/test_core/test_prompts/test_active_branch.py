from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deepeval.confident.api import Endpoints, HttpMethods
from deepeval.prompt import Prompt


@pytest.fixture
def prompt_api(monkeypatch):
    posted = []
    queried = []

    def send_request(method, endpoint, body=None, params=None, **kwargs):
        if method == HttpMethods.POST:
            assert endpoint == Endpoints.PROMPTS_ENDPOINT
            posted.append(body)
            return {"promptId": "prompt-id"}, "https://example.invalid/prompt"
        assert endpoint == Endpoints.PROMPTS_COMMITS_ENDPOINT
        branch = (params or {}).get("branch")
        queried.append(branch)
        return {
            "commits": [
                {
                    "id": "commit-id",
                    "hash": f"{branch or 'main'}-hash",
                    "message": "test",
                }
            ]
        }, None

    api = SimpleNamespace(send_request=Mock(side_effect=send_request))
    monkeypatch.setattr("deepeval.prompt.prompt.Api", lambda **kwargs: api)
    return api, posted, queried


@pytest.mark.parametrize("branch", [None, "feature"])
@pytest.mark.parametrize("stored_hash", [None, "latest"])
def test_latest_hash_uses_the_active_branch(prompt_api, branch, stored_hash):
    _, _, queried = prompt_api
    prompt = Prompt(alias="example", branch=branch)
    prompt.hash = stored_hash

    assert prompt.hash == f"{branch or 'main'}-hash"
    assert queried == [branch]


@pytest.mark.parametrize(
    "initial_branch, override",
    [(None, None), ("feature", None), ("main", "feature"), ("feature", "main")],
)
def test_push_records_the_target_branch_and_its_commit(
    prompt_api, initial_branch, override
):
    _, posted, queried = prompt_api
    target = override or initial_branch
    prompt = Prompt(alias="example", text_template="old", branch=initial_branch)

    prompt.push(text="Hello {name}", branch=override, _verbose=False)

    assert posted[0].get("branch") == target
    assert queried == [target]
    assert prompt.branch == target
    assert prompt.hash == f"{target or 'main'}-hash"
    assert prompt.interpolate(name="Ada") == "Hello Ada"


@pytest.mark.parametrize("branch", [None, "feature"])
def test_explicit_commit_hash_does_not_query_latest(prompt_api, branch):
    api, _, _ = prompt_api
    prompt = Prompt(alias="example", branch=branch)
    prompt.hash = "pinned-hash"

    assert prompt.hash == "pinned-hash"
    api.send_request.assert_not_called()


def test_failed_push_does_not_change_the_active_branch(prompt_api):
    api, _, _ = prompt_api
    prompt = Prompt(alias="example", text_template="old", branch="main")
    prompt.hash = "original-hash"
    api.send_request.side_effect = RuntimeError("request failed")

    with pytest.raises(RuntimeError, match="request failed"):
        prompt.push(text="replacement", branch="feature", _verbose=False)

    assert prompt.branch == "main"
    assert prompt.hash == "original-hash"
    assert prompt.text_template == "old"
