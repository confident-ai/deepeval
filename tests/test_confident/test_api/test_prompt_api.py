import asyncio
import json
from typing import List, Optional

import pytest
from pydantic import BaseModel, Field

import deepeval.prompt.prompt as prompt_mod
from deepeval.confident.api import ConfidentApiError
from deepeval.prompt import (
    Prompt,
    PromptActionTrigger,
    PromptMessage,
    PromptToolCall,
    PromptTestRunSource,
    PullRequestStatus,
    Tool,
)
from deepeval.prompt.api import ToolMode
from deepeval.test_case import MLLMImage
from tests.test_confident.test_api.helpers import install_fake_api

PROMPT = "/v2/prompts/p1"
COMMIT = {"id": "c9", "hash": "bab04ce", "message": "Merged"}
USER = {"id": "u1", "email": "ana@example.com", "name": "Ana", "image": None}
PULL_REQUEST = {
    "id": "pr1",
    "title": "Shorter greeting",
    "status": "OPEN",
    "sourceBranchId": "b-feature",
    "targetBranchId": "b-main",
    "createdBy": USER,
    "createdAt": "2026-12-01T10:00:00.000Z",
    "mergedAt": None,
    "description": None,
    "mergedBy": None,
    "mergeCommit": None,
    "updatedAt": "2026-12-01T10:00:00.000Z",
}
ACTION = {
    "id": "act1",
    "promptId": "p1",
    "enabled": True,
    "trigger": ["COMMIT"],
    "evalTask": {
        "id": "e1",
        "name": "Greeting regression",
        "datasetId": "d1",
        "evaluatorCollectionId": "ec1",
        "variableMapping": {"name": "Input"},
    },
    "createdAt": "2026-12-01T10:00:00.000Z",
    "updatedAt": "2026-12-01T10:00:00.000Z",
}


class Source(BaseModel):
    url: str
    title: Optional[str] = None


class Answer(BaseModel):
    text: str = Field(description="The answer in one sentence")
    sources: List[Source]


class SearchArgs(BaseModel):
    query: str
    limit: int


@pytest.fixture
def server(monkeypatch):
    fake = install_fake_api(monkeypatch)
    fake.route(
        "GET",
        "/v2/prompts",
        {
            "prompts": [
                {"id": "p0", "alias": "greeting-v2", "type": "TEXT"},
                {"id": "p1", "alias": "greeting", "type": "TEXT"},
            ]
        },
    )
    fake.route(
        "GET",
        f"{PROMPT}/branches",
        {
            "branches": [
                {"id": "b-main", "name": "main"},
                {"id": "b-feature", "name": "feature"},
            ]
        },
    )
    return fake


@pytest.fixture
def cache_file(monkeypatch, tmp_path):
    path = tmp_path / "prompt-cache.json"
    path.write_text(
        json.dumps({"greeting": {"version": {}}, "other": {"version": {}}})
    )
    monkeypatch.setattr(prompt_mod, "CACHE_FILE_NAME", str(path))
    monkeypatch.setattr(prompt_mod, "HIDDEN_DIR", str(tmp_path))
    return path


LABELLED_CACHE = {
    "greeting": {
        "label": {"production": {"hash": "old"}, "staging": {"hash": "old"}},
        "version": {},
    },
    "other": {"version": {}},
}


def _start_refresh(prompt, cache_key, cache_value):
    loop = prompt_mod._get_or_create_polling_loop()

    async def start():
        return asyncio.create_task(asyncio.sleep(3600))

    task = asyncio.run_coroutine_threadsafe(start(), loop).result(5)
    prompt._polling_tasks.setdefault(cache_key, {})[cache_value] = task
    prompt._refresh_map.setdefault(cache_key, {})[cache_value] = 60
    return task


def _cancelled(task) -> bool:
    loop = prompt_mod._get_or_create_polling_loop()
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0.05), loop).result(5)
    return task.cancelled()


class TestPush:
    def test_sends_a_v2_body_with_json_schemas_and_tools_by_name(self, server):
        server.route(
            "POST", "/v2/prompts", {"promptId": "p1", "hash": "f00d123"}
        )
        prompt = Prompt(alias="greeting")

        prompt.push(
            text="Hello, {name}!",
            output_schema=Answer,
            tools=[
                Tool(
                    name="search",
                    description="Searches the docs",
                    mode=ToolMode.STRICT,
                    structured_schema=SearchArgs,
                    version="00.00.02",
                )
            ],
            branch="feature",
            commit_message="Ask for one sentence",
            _verbose=False,
        )

        assert server.calls[-1]["json"] == {
            "alias": "greeting",
            "text": "Hello, {name}!",
            "tools": [
                {
                    "name": "search",
                    "description": "Searches the docs",
                    "mode": "STRICT",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "additionalProperties": False,
                        "required": ["query", "limit"],
                    },
                    "version": "00.00.02",
                }
            ],
            "interpolationType": "FSTRING",
            "outputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "sources": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string"},
                                "title": {"type": "string"},
                            },
                            "additionalProperties": False,
                            "required": ["url"],
                        },
                    },
                },
                "additionalProperties": False,
                "required": ["text", "sources"],
                "title": "Answer",
            },
            "branch": "feature",
            "commitMessage": "Ask for one sentence",
        }
        assert (prompt._prompt_id, prompt.hash) == ("p1", "f00d123")

    def test_sends_tool_calls_and_the_images_messages_reference(self, server):
        server.route(
            "POST", "/v2/prompts", {"promptId": "p1", "hash": "f00d123"}
        )
        image = MLLMImage(url="https://example.com/chart.png")
        prompt = Prompt(alias="greeting")

        prompt.push(
            messages=[
                PromptMessage(role="user", content=f"Describe {image}"),
                PromptMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        PromptToolCall(
                            id="call_1",
                            name="search",
                            arguments={"query": "chart"},
                        )
                    ],
                ),
                PromptMessage(
                    role="tool", content="A bar chart", tool_call_id="call_1"
                ),
            ],
            _verbose=False,
        )

        body = server.calls[-1]["json"]
        assert body["messages"][1]["tool_calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "search",
                    "arguments": '{"query": "chart"}',
                },
            }
        ]
        assert body["messages"][2]["tool_call_id"] == "call_1"
        assert list(body["imagesMapping"]) == [image._id]


def test_interpolate_keeps_tool_calls_on_messages():
    prompt = Prompt(
        alias="greeting",
        messages_template=[
            PromptMessage(role="user", content="Hi {name}"),
            PromptMessage(
                role="assistant",
                content="",
                tool_calls=[
                    PromptToolCall(id="call_1", name="lookup", arguments="{}")
                ],
            ),
            PromptMessage(role="tool", content="Ana", tool_call_id="call_1"),
        ],
    )

    assert prompt.interpolate(name="Ana") == [
        {"role": "user", "content": "Hi Ana"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "Ana", "tool_call_id": "call_1"},
    ]


class TestPromptIdentity:
    def test_resolves_the_prompt_with_exactly_this_alias(self, server):
        server.route("GET", f"{PROMPT}/labels", {"labels": []})

        Prompt(alias="greeting").list_labels()

        assert server.calls[0]["params"] == {"alias": "greeting"}
        assert server.calls[1]["path"] == f"{PROMPT}/labels"

    def test_raises_when_no_prompt_has_exactly_this_alias(self, server):
        with pytest.raises(
            ConfidentApiError,
            match="No prompt with alias 'Greeting' exists in your project.",
        ):
            Prompt(alias="Greeting").list_labels()

    def test_rename_moves_the_prompt_to_its_new_alias_and_drops_its_cache(
        self, server, cache_file
    ):
        server.route(
            "PUT",
            PROMPT,
            {"id": "p1", "alias": "welcome", "type": "TEXT", "labels": []},
        )
        prompt = Prompt(alias="greeting")

        details = prompt.rename("welcome", _verbose=False)

        assert server.calls[-1]["json"] == {"alias": "welcome"}
        assert (prompt.alias, details.alias) == ("welcome", "welcome")
        assert json.loads(cache_file.read_text()) == {"other": {"version": {}}}

    def test_delete_forgets_the_prompt_and_drops_its_cache(
        self, server, cache_file
    ):
        server.route("DELETE", PROMPT, {"id": "p1"})
        prompt = Prompt(alias="greeting")
        prompt._prompt_id, prompt._commit_id = "p1", "c1"

        prompt.delete(_verbose=False)

        assert not prompt._is_synced
        assert json.loads(cache_file.read_text()) == {"other": {"version": {}}}

    def test_delete_stops_refreshing_the_deleted_prompt(self, server):
        server.route("DELETE", PROMPT, {"id": "p1"})
        prompt = Prompt(alias="greeting")
        refresh = _start_refresh(prompt, "hash", "latest")

        prompt.delete(_verbose=False)

        assert _cancelled(refresh)
        assert prompt._polling_tasks["hash"] == {}


class TestLabelsAndCommits:
    def test_lists_labels_with_their_versions(self, server):
        server.route(
            "GET",
            f"{PROMPT}/labels",
            {"labels": [{"label": "production", "version": "00.00.02"}]},
        )

        labels = Prompt(alias="greeting").list_labels()

        assert [(l.label, l.version) for l in labels] == [
            ("production", "00.00.02")
        ]

    def test_set_label_points_it_at_a_version(self, server):
        server.route(
            "PUT",
            f"{PROMPT}/labels/production",
            {"label": "production", "version": "00.00.03"},
        )

        label = Prompt(alias="greeting").set_label(
            "production", "00.00.03", _verbose=False
        )

        assert server.calls[-1]["json"] == {"version": "00.00.03"}
        assert label.version == "00.00.03"

    def test_set_label_drops_only_that_labels_cached_prompt(
        self, server, cache_file
    ):
        cache_file.write_text(json.dumps(LABELLED_CACHE))
        server.route(
            "PUT",
            f"{PROMPT}/labels/production",
            {"label": "production", "version": "00.00.03"},
        )

        Prompt(alias="greeting").set_label(
            "production", "00.00.03", _verbose=False
        )

        assert json.loads(cache_file.read_text()) == {
            "greeting": {"label": {"staging": {"hash": "old"}}, "version": {}},
            "other": {"version": {}},
        }

    def test_delete_label_returns_the_version_it_pointed_at(self, server):
        server.route(
            "DELETE",
            f"{PROMPT}/labels/staging",
            {"label": "staging", "version": "00.00.01"},
        )

        label = Prompt(alias="greeting").delete_label("staging", _verbose=False)

        assert label.version == "00.00.01"

    def test_delete_label_drops_its_cache_and_stops_its_refresh(
        self, server, cache_file
    ):
        cache_file.write_text(json.dumps(LABELLED_CACHE))
        server.route(
            "DELETE",
            f"{PROMPT}/labels/staging",
            {"label": "staging", "version": "00.00.01"},
        )
        prompt = Prompt(alias="greeting")
        staging = _start_refresh(prompt, "label", "staging")
        production = _start_refresh(prompt, "label", "production")

        prompt.delete_label("staging", _verbose=False)

        assert _cancelled(staging)
        assert not production.cancelled()
        assert list(prompt._polling_tasks["label"]) == ["production"]
        assert json.loads(cache_file.read_text())["greeting"]["label"] == {
            "production": {"hash": "old"}
        }
        prompt._stop_polling()

    def test_list_commit_test_runs_filters_by_source(self, server):
        server.route(
            "GET",
            f"{PROMPT}/commits/bab04ce/test-runs",
            {
                "testRuns": [
                    {
                        "id": "tr1",
                        "createdAt": "2026-12-01T10:00:00.000Z",
                        "identifier": None,
                        "status": "COMPLETED",
                        "source": "automated",
                        "testsPassed": 9,
                        "testsFailed": 1,
                        "totalTests": 10,
                        "runDuration": 12.5,
                        "evaluationCost": None,
                        "datasetAlias": "greetings",
                        "evaluatorCollectionName": "Tone",
                        "actionName": "Greeting regression",
                    }
                ],
                "totalTestRuns": 1,
                "page": 1,
                "pageSize": 25,
            },
        )

        runs = Prompt(alias="greeting").list_commit_test_runs(
            "bab04ce", page_size=25, source=PromptTestRunSource.AUTOMATED
        )

        assert server.calls[-1]["params"] == {
            "pageSize": "25",
            "source": "automated",
        }
        assert runs.test_runs[0].tests_passed == 9


class TestBranchesAndPullRequests:
    def test_merge_branch_addresses_the_branch_by_its_id(self, server):
        server.route("POST", f"{PROMPT}/branches/b-feature/merge", COMMIT)

        commit = Prompt(alias="greeting").merge_branch(
            "feature", message="Ship it", _verbose=False
        )

        assert server.calls[-1]["json"] == {"message": "Ship it"}
        assert commit.id == "c9"

    def test_raises_for_a_branch_the_prompt_does_not_have(self, server):
        with pytest.raises(
            ConfidentApiError,
            match="No branch 'missing' exists on prompt 'greeting'.",
        ):
            Prompt(alias="greeting").merge_branch("missing", _verbose=False)

    def test_create_pull_request_resolves_both_branches(self, server):
        server.route("POST", f"{PROMPT}/pull-requests", {"id": "pr1"})

        pull_request_id = Prompt(alias="greeting").create_pull_request(
            "Shorter greeting",
            source_branch="feature",
            description="Cuts the greeting to one line.",
            _verbose=False,
        )

        assert pull_request_id == "pr1"
        assert server.calls[-1]["json"] == {
            "title": "Shorter greeting",
            "sourceBranchId": "b-feature",
            "targetBranchId": "b-main",
            "description": "Cuts the greeting to one line.",
        }

    def test_list_pull_requests_filters_by_source_branch_and_status(
        self, server
    ):
        server.route(
            "GET",
            f"{PROMPT}/pull-requests",
            {
                "pullRequests": [PULL_REQUEST],
                "totalPullRequests": 1,
                "page": 1,
                "pageSize": 25,
            },
        )

        result = Prompt(alias="greeting").list_pull_requests(
            status=PullRequestStatus.OPEN, source_branch="feature"
        )

        assert server.calls[-1]["params"] == {
            "status": "OPEN",
            "sourceBranchId": "b-feature",
        }
        assert result.pull_requests[0].created_by.email == "ana@example.com"

    def test_update_close_and_merge_address_the_pull_request(self, server):
        merged = {**PULL_REQUEST, "status": "MERGED"}
        server.route("PUT", f"{PROMPT}/pull-requests/pr1", merged)
        server.route("POST", f"{PROMPT}/pull-requests/pr1/close", {"id": "pr1"})
        server.route("POST", f"{PROMPT}/pull-requests/pr1/merge", COMMIT)
        prompt = Prompt(alias="greeting")

        updated = prompt.update_pull_request(
            "pr1", "Shorter greeting", _verbose=False
        )
        prompt.close_pull_request("pr1", _verbose=False)
        commit = prompt.merge_pull_request("pr1", _verbose=False)

        writes = [c for c in server.calls if c["method"] != "GET"]
        assert [(c["method"], c["path"]) for c in writes] == [
            ("PUT", f"{PROMPT}/pull-requests/pr1"),
            ("POST", f"{PROMPT}/pull-requests/pr1/close"),
            ("POST", f"{PROMPT}/pull-requests/pr1/merge"),
        ]
        assert writes[0]["json"] == {"title": "Shorter greeting"}
        assert updated.status == PullRequestStatus.MERGED
        assert commit.hash == "bab04ce"

    def test_update_pull_request_clears_the_description_on_none(self, server):
        server.route("PUT", f"{PROMPT}/pull-requests/pr1", PULL_REQUEST)

        Prompt(alias="greeting").update_pull_request(
            "pr1", "Shorter greeting", description=None, _verbose=False
        )

        assert server.calls[-1]["json"] == {
            "title": "Shorter greeting",
            "description": None,
        }


class TestPromptActions:
    @pytest.fixture
    def lookups(self, server):
        server.route(
            "GET",
            "/v2/datasets",
            {
                "datasets": [
                    {"id": "d1", "alias": "greetings", "multiTurn": False}
                ]
            },
        )
        server.route(
            "GET",
            "/v2/evaluator-collections",
            {
                "evaluatorCollections": [
                    {"id": "ec0", "name": "Tone v2"},
                    {"id": "ec1", "name": "Tone"},
                ]
            },
        )
        return server

    def test_create_looks_up_the_dataset_and_evaluator_collection_by_name(
        self, lookups
    ):
        lookups.route("POST", f"{PROMPT}/prompt-actions", {"id": "act1"})

        action_id = Prompt(alias="greeting").create_action(
            "Greeting regression",
            [PromptActionTrigger.COMMIT],
            dataset="greetings",
            evaluator_collection="Tone",
            variable_mapping={"name": "Input"},
            _verbose=False,
        )

        assert action_id == "act1"
        assert lookups.calls[-1]["json"] == {
            "trigger": ["COMMIT"],
            "evalTask": {
                "name": "Greeting regression",
                "datasetId": "d1",
                "evaluatorCollectionId": "ec1",
                "variableMapping": {"name": "Input"},
            },
        }

    def test_create_raises_for_an_evaluator_collection_that_does_not_exist(
        self, lookups
    ):
        with pytest.raises(
            ConfidentApiError,
            match="No evaluator collection with name 'Missing' exists in your project.",
        ):
            Prompt(alias="greeting").create_action(
                "Greeting regression",
                [PromptActionTrigger.COMMIT],
                evaluator_collection="Missing",
                _verbose=False,
            )

    def test_update_that_only_toggles_enabled_sends_no_eval_task(self, server):
        server.route("PUT", f"{PROMPT}/prompt-actions/act1", ACTION)

        action = Prompt(alias="greeting").update_action(
            "act1", enabled=False, _verbose=False
        )

        assert server.calls[-1]["json"] == {"enabled": False}
        assert action.name == "Greeting regression"

    def test_update_keeps_the_current_name_when_changing_the_eval_task(
        self, lookups
    ):
        lookups.route(
            "GET", f"{PROMPT}/prompt-actions", {"promptActions": [ACTION]}
        )
        lookups.route("PUT", f"{PROMPT}/prompt-actions/act1", ACTION)

        Prompt(alias="greeting").update_action(
            "act1", evaluator_collection="Tone", _verbose=False
        )

        assert lookups.calls[-1]["json"] == {
            "evalTask": {
                "name": "Greeting regression",
                "evaluatorCollectionId": "ec1",
            }
        }

    def test_update_detaches_the_dataset_when_passed_none(self, lookups):
        lookups.route(
            "GET", f"{PROMPT}/prompt-actions", {"promptActions": [ACTION]}
        )
        lookups.route("PUT", f"{PROMPT}/prompt-actions/act1", ACTION)

        Prompt(alias="greeting").update_action(
            "act1", dataset=None, _verbose=False
        )

        assert lookups.calls[-1]["json"] == {
            "evalTask": {"name": "Greeting regression", "datasetId": None}
        }

    def test_list_returns_each_action_flat(self, server):
        server.route(
            "GET", f"{PROMPT}/prompt-actions", {"promptActions": [ACTION]}
        )

        action = Prompt(alias="greeting").list_actions()[0]

        assert (action.id, action.name, action.triggers) == (
            "act1",
            "Greeting regression",
            [PromptActionTrigger.COMMIT],
        )
        assert (action.dataset_id, action.evaluator_collection_id) == (
            "d1",
            "ec1",
        )
        assert action.variable_mapping == {"name": "Input"}

    def test_delete_addresses_the_action(self, server):
        server.route("DELETE", f"{PROMPT}/prompt-actions/act1", {"id": "act1"})

        Prompt(alias="greeting").delete_action("act1", _verbose=False)

        assert server.calls[-1]["method"] == "DELETE"
        assert server.calls[-1]["path"] == f"{PROMPT}/prompt-actions/act1"
