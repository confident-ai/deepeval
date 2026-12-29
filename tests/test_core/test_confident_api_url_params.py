from types import SimpleNamespace
from urllib.parse import unquote

import aiohttp
import pytest
import requests
import yarl

from deepeval.confident import api as confident_api
from deepeval.confident.api import Api, Endpoints, HttpMethods
from deepeval.dataset import EvaluationDataset
from deepeval.prompt import Prompt


class _FakeSyncResponse:
    status_code = 200
    text = '{"success": true, "data": {}}'

    def __init__(self, data=None):
        self._data = {} if data is None else data

    def json(self):
        return {"success": True, "data": self._data}


class _FakeAsyncResponse:
    status = 200

    async def json(self):
        return {"success": True, "data": {}}

    async def text(self):
        return '{"success": true, "data": {}}'

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def _make_api(base_url: str = "https://api.test") -> Api:
    api = Api(api_key="test-key")
    api.base_api_url = base_url
    return api


@pytest.mark.parametrize(
    ("endpoint", "url_params", "expected_path"),
    [
        (
            Endpoints.PROMPTS_BRANCH_ENDPOINT,
            {"alias": "greeting", "name": "feature/onboarding"},
            "/v1/prompts/greeting/branches/feature%2Fonboarding",
        ),
        (
            Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
            {"alias": "faq?v=2"},
            "/v1/datasets/faq%3Fv%3D2/versions",
        ),
        (
            Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
            {"alias": "v1#prod"},
            "/v1/datasets/v1%23prod/versions",
        ),
        (
            Endpoints.METRIC_ENDPOINT,
            {"name": "100% Faithfulness"},
            "/v1/metric/100%25%20Faithfulness",
        ),
        (
            Endpoints.METRIC_ENDPOINT,
            {"name": "100%20pass"},
            "/v1/metric/100%2520pass",
        ),
        (
            Endpoints.V2_PROMPT_LABEL_ENDPOINT,
            {"promptId": "p1", "label": "café/v1"},
            "/v2/prompts/p1/labels/caf%C3%A9%2Fv1",
        ),
        (
            Endpoints.PROMPTS_BRANCH_ENDPOINT,
            {"alias": "app:name", "name": "dev"},
            "/v1/prompts/app%3Aname/branches/dev",
        ),
    ],
)
def test_send_request_percent_encodes_url_params(
    endpoint, url_params, expected_path
):
    api = _make_api()
    captured_urls = []

    def fake_http_request(
        method, url, headers=None, json=None, params=None, timeout=None
    ):
        captured_urls.append(url)
        return _FakeSyncResponse()

    api._http_request = fake_http_request

    api.send_request(HttpMethods.GET, endpoint, url_params=url_params)

    assert captured_urls == [f"https://api.test{expected_path}"]
    prepared = requests.Request(
        "GET", captured_urls[0], params={"page": "1"}
    ).prepare()
    assert prepared.path_url == f"{expected_path}?page=1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "url_params", "expected_path", "expected_segment"),
    [
        (
            Endpoints.PROMPTS_BRANCH_ENDPOINT,
            {"alias": "greeting", "name": "feature/onboarding"},
            "/v1/prompts/greeting/branches/feature%2Fonboarding",
            "feature/onboarding",
        ),
        (
            Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
            {"alias": "faq?v=2"},
            "/v1/datasets/faq%3Fv%3D2/versions",
            "faq?v=2",
        ),
        (
            Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
            {"alias": "v1#prod"},
            "/v1/datasets/v1%23prod/versions",
            "v1#prod",
        ),
        (
            Endpoints.METRIC_ENDPOINT,
            {"name": "100%20pass"},
            "/v1/metric/100%2520pass",
            "100%20pass",
        ),
        (
            Endpoints.PROMPTS_BRANCH_ENDPOINT,
            {"alias": "app:name", "name": "dev"},
            "/v1/prompts/app%3Aname/branches/dev",
            "app:name",
        ),
    ],
)
async def test_a_send_request_percent_encodes_url_params(
    monkeypatch, endpoint, url_params, expected_path, expected_segment
):
    api = _make_api()
    captured_urls = []

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def request(self, method, url, **kwargs):
            captured_urls.append(url)
            return _FakeAsyncResponse()

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)

    await api.a_send_request(HttpMethods.GET, endpoint, url_params=url_params)

    assert captured_urls == [f"https://api.test{expected_path}"]
    parsed = yarl.URL(captured_urls[0]).update_query({"page": "1"})
    assert parsed.query == {"page": "1"}
    assert parsed.fragment == ""
    raw_segments = [unquote(seg) for seg in parsed.raw_path.split("/") if seg]
    assert expected_segment in raw_segments


def test_build_url_does_not_alter_base_api_url_or_overlapping_placeholders():
    api = _make_api(base_url="http://user:name@localhost:8000")

    metric_url = api._build_url(Endpoints.METRIC_ENDPOINT, {"name": "tone"})
    assert metric_url == "http://user:name@localhost:8000/v1/metric/tone"

    synthetic = SimpleNamespace(value="/v1/:id/items/:id2/:missing")
    built = api._build_url(
        synthetic, {"id": "first", "id2": "second", "unused": "ignored"}
    )
    assert (
        built
        == "http://user:name@localhost:8000/v1/first/items/second/:missing"
    )


def test_build_url_preserves_unreserved_characters_and_converts_non_strings():
    api = _make_api()
    url = api._build_url(
        Endpoints.PROMPTS_VERSION_ID_ENDPOINT,
        {"alias": "my_prompt-1.0~beta", "version": 42},
    )
    assert url == "https://api.test/v1/prompts/my_prompt-1.0~beta/versions/42"


def test_sdk_callers_encode_special_characters_in_aliases_branches_and_labels(
    monkeypatch,
):
    captured = []

    def fake_http_request(
        self, method, url, headers=None, json=None, params=None, timeout=None
    ):
        captured.append((method, url))
        if url.endswith("/v2/prompts"):
            return _FakeSyncResponse(
                {"prompts": [{"id": "p1", "alias": "greeting", "type": "TEXT"}]}
            )
        if url.endswith("/versions"):
            return _FakeSyncResponse({"versions": []})
        if "/labels/" in url:
            return _FakeSyncResponse(
                {"label": "release/v2", "version": "00.00.01"}
            )
        return _FakeSyncResponse({})

    monkeypatch.setenv("CONFIDENT_API_KEY", "test-key")
    monkeypatch.setenv("CONFIDENT_BASE_URL", "https://api.test")
    from deepeval.config.settings import reset_settings

    reset_settings(reload_dotenv=False)
    monkeypatch.setattr(confident_api.Api, "_http_request", fake_http_request)

    Prompt(alias="team/greeting").delete_branch(
        "feature/onboarding", _verbose=False
    )
    Prompt(alias="greeting").set_label("release/v2", "00.00.01", _verbose=False)
    EvaluationDataset(confident_api_key="test-key").get_versions(
        alias="faq?v=2#prod"
    )

    assert (
        "DELETE",
        "https://api.test/v1/prompts/team%2Fgreeting/branches/feature%2Fonboarding",
    ) in captured
    assert (
        "PUT",
        "https://api.test/v2/prompts/p1/labels/release%2Fv2",
    ) in captured
    assert (
        "GET",
        "https://api.test/v1/datasets/faq%3Fv%3D2%23prod/versions",
    ) in captured
