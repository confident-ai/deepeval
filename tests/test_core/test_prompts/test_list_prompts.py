from deepeval.prompt import PromptType, list_prompts
from tests.test_core.helpers import install_fake_api


def test_list_prompts_returns_each_prompt_summary(monkeypatch):
    server = install_fake_api(monkeypatch)
    server.route(
        "GET",
        "/v2/prompts",
        {
            "prompts": [
                {"id": "p1", "alias": "greeting", "type": "TEXT"},
                {"id": "p2", "alias": "support-agent", "type": "LIST"},
            ]
        },
    )

    prompts = list_prompts()

    assert server.calls == [
        {"method": "GET", "path": "/v2/prompts", "json": None, "params": None}
    ]
    assert [(p.id, p.alias, p.type) for p in prompts] == [
        ("p1", "greeting", PromptType.TEXT),
        ("p2", "support-agent", PromptType.LIST),
    ]
