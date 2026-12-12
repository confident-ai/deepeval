import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from deepeval.config.settings import get_settings, reset_settings
from deepeval.prompt import Prompt
from deepeval.prompt.prompt import CACHE_FILE_NAME


@pytest.fixture
def delayed_prompt_server(monkeypatch):
    received = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(urlsplit(self.path))
            received.set()
            release.wait(timeout=1)
            body = json.dumps(
                {
                    "id": "prompt-id",
                    "hash": "commit-hash",
                    "version": "1",
                    "label": "production",
                    "branch": "main",
                    "text": "Updated {name}",
                    "type": "TEXT",
                    "interpolationType": "FSTRING",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            finished.set()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(
        "CONFIDENT_BASE_URL", f"http://127.0.0.1:{server.server_port}"
    )
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    reset_settings(reload_dotenv=False)
    try:
        yield received, release, finished, requests
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class ObservedPrompt(Prompt):
    def __init__(self):
        super().__init__(alias="example", confident_api_key="test-only")
        self.updated = asyncio.Event()

    def _write_to_cache(self, **kwargs):
        super()._write_to_cache(**kwargs)
        self.updated.set()


@pytest.mark.parametrize("use_proxy", [False, True], ids=["direct", "proxy"])
@pytest.mark.parametrize(
    ("version", "label", "branch", "path", "query"),
    [
        ("1", None, None, "/v1/prompts/example/versions/1", {}),
        (None, "production", None, "/v1/prompts/example/labels/production", {}),
        (
            None,
            None,
            "main",
            "/v1/prompts/example/commits/latest",
            {"branch": ["main"]},
        ),
        (None, None, None, "/v1/prompts/example/commits/latest", {}),
    ],
)
def test_refresh_keeps_event_loop_responsive(
    delayed_prompt_server,
    version,
    label,
    branch,
    path,
    query,
    use_proxy,
    monkeypatch,
):
    received, release, finished, requests = delayed_prompt_server
    if use_proxy:
        monkeypatch.setenv("http_proxy", get_settings().CONFIDENT_BASE_URL)
        monkeypatch.setenv("no_proxy", "")
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv(
            "CONFIDENT_BASE_URL", "http://prompt-refresh.invalid"
        )
        reset_settings(reload_dotenv=False)

    async def run():
        prompt = ObservedPrompt()
        await prompt.create_polling_task(
            version, label, None, branch, refresh=1
        )
        tasks = [
            task
            for group in prompt._polling_tasks.values()
            for task in group.values()
        ]
        try:
            assert await asyncio.to_thread(received.wait, 3)
            assert (
                not finished.is_set()
            ), "HTTP waiting blocked other event-loop work"
            release.set()
            await asyncio.wait_for(prompt.updated.wait(), timeout=3)
            assert prompt.interpolate(name="reader") == "Updated reader"
            cache_key = (
                "version"
                if version
                else "label" if label else "branch" if branch else "hash"
            )
            cache_value = version or label or branch or "commit-hash"
            cache = json.loads(Path(CACHE_FILE_NAME).read_text())
            assert (
                cache["example"][cache_key][cache_value]["template"]
                == "Updated {name}"
            )
            assert requests[0].path == path
            assert parse_qs(requests[0].query) == query
            if use_proxy:
                assert requests[0].hostname == "prompt-refresh.invalid"
        finally:
            release.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())
