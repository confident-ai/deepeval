FAKE_API_BASE_URL = "https://api.test"


class _FakeApiResponse:
    def __init__(self, payload: dict):
        self.status_code = 200
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


class FakeApiServer:
    """Answers `Api` requests from routes registered per (method, path)."""

    def __init__(self):
        self.routes = {}
        self.calls = []
        self.api_keys = []

    def route(self, method, path, data, link=None):
        self.routes[(method, path)] = (data, link)

    def handle(
        self, method, url, headers=None, json=None, params=None, timeout=None
    ):
        path = url[len(FAKE_API_BASE_URL) :]
        self.calls.append(
            {"method": method, "path": path, "json": json, "params": params}
        )
        self.api_keys.append((headers or {}).get("CONFIDENT-API-KEY"))
        data, link = self.routes[(method, path)]
        return _FakeApiResponse({"success": True, "data": data, "link": link})


def install_fake_api(monkeypatch) -> FakeApiServer:
    from deepeval.config.settings import reset_settings
    from deepeval.confident.api import Api

    monkeypatch.setenv("CONFIDENT_API_KEY", "test-key")
    monkeypatch.setenv("CONFIDENT_BASE_URL", FAKE_API_BASE_URL)
    reset_settings(reload_dotenv=False)
    server = FakeApiServer()
    monkeypatch.setattr(
        Api,
        "_http_request",
        lambda self, *args, **kwargs: server.handle(*args, **kwargs),
    )

    async def a_send_request(self, *args, **kwargs):
        return self.send_request(*args, **kwargs)

    monkeypatch.setattr(Api, "a_send_request", a_send_request)
    return server
