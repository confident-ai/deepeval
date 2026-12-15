from deepeval.prompt import Prompt
from deepeval.test_run.hyperparameters import process_hyperparameters
from tests.test_core.helpers import install_fake_api

PULLED_COMMIT = {
    "id": "commit-row-id",
    "hash": "bab04ce",
    "version": "00.00.01",
    "text": "Hello, {name}!",
    "type": "TEXT",
    "interpolationType": "FSTRING",
}


def _pull(prompt: Prompt):
    prompt.pull(
        version="00.00.01",
        refresh=0,
        default_to_cache=False,
        write_to_cache=False,
    )


def test_pull_keeps_the_commit_id_apart_from_the_prompt_id(monkeypatch):
    server = install_fake_api(monkeypatch)
    server.route("GET", "/v1/prompts/greeting/versions/00.00.01", PULLED_COMMIT)
    prompt = Prompt(alias="greeting")

    _pull(prompt)

    assert prompt._commit_id == "commit-row-id"
    assert prompt._prompt_id is None
    assert prompt._is_synced


def test_push_records_the_prompt_id(monkeypatch):
    server = install_fake_api(monkeypatch)
    server.route(
        "POST",
        "/v1/prompts",
        {"promptId": "prompt-id", "hash": "bab04ce"},
        link="https://app.test/prompts/prompt-id",
    )
    server.route(
        "GET",
        "/v1/prompts/greeting/commits",
        {"commits": [{"id": "c1", "hash": "bab04ce", "message": "First"}]},
    )
    prompt = Prompt(alias="greeting")

    prompt.push(text="Hello, {name}!", _verbose=False)

    assert prompt._prompt_id == "prompt-id"
    assert prompt._is_synced


def test_a_pulled_prompt_is_logged_by_hash_without_being_pushed_again(
    monkeypatch,
):
    server = install_fake_api(monkeypatch)
    server.route("GET", "/v1/prompts/greeting/versions/00.00.01", PULLED_COMMIT)
    prompt = Prompt(alias="greeting")
    _pull(prompt)

    hyperparameters = process_hyperparameters({"prompt": prompt})

    assert hyperparameters["prompt"].id == "bab04ce"
    assert [call["method"] for call in server.calls] == ["GET"]
