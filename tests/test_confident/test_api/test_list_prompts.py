from deepeval.prompt import Prompt, PromptType
from tests.test_confident.test_api.helpers import install_fake_api

PROMPTS = {
    "prompts": [
        {"id": "p1", "alias": "greeting", "type": "TEXT"},
        {"id": "p2", "alias": "support-agent", "type": "LIST"},
    ]
}


def test_list_returns_each_prompt_summary(monkeypatch):
    server = install_fake_api(monkeypatch)
    server.route("GET", "/v2/prompts", PROMPTS)

    prompts = Prompt.list()

    assert server.calls == [
        {"method": "GET", "path": "/v2/prompts", "json": None, "params": None}
    ]
    assert [(p.id, p.alias, p.type) for p in prompts] == [
        ("p1", "greeting", PromptType.TEXT),
        ("p2", "support-agent", PromptType.LIST),
    ]


def test_list_uses_the_api_key_passed_in(monkeypatch):
    server = install_fake_api(monkeypatch)
    server.route("GET", "/v2/prompts", PROMPTS)

    Prompt.list(confident_api_key="other-project-key")

    assert server.api_keys == ["other-project-key"]
