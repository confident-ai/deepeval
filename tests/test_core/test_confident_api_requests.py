"""`Api` must give up on a server it cannot talk to, not hang the run."""

import pytest
import requests

from deepeval.confident.api import Api, Endpoints, HttpMethods


class _Response:
    status_code = 200

    def json(self):
        return {"success": True, "data": {"id": "run-id"}, "link": "link"}


def _fake_network(monkeypatch, respond):
    """Answer the nth attempt with `respond(n)`, with no wait in between.
    Returns the arguments of every attempt."""
    sent = []

    def request(self, **kwargs):
        sent.append(kwargs)
        return respond(len(sent))

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(Api._http_request.retry, "sleep", lambda _: None)
    return sent


def _send(**kwargs):
    return Api(api_key="confident_us_org_xxx").send_request(
        method=HttpMethods.POST,
        endpoint=Endpoints.TEST_RUN_ENDPOINT,
        body={},
        **kwargs,
    )


def test_permanent_ssl_error_is_raised_after_a_few_attempts(
    monkeypatch, caplog
):
    def untrusted(attempt):
        assert attempt <= 20, "retried forever"
        raise requests.exceptions.SSLError("certificate verify failed")

    sent = _fake_network(monkeypatch, untrusted)

    with pytest.raises(
        requests.exceptions.SSLError, match="certificate verify failed"
    ):
        _send()

    assert len(sent) == 5
    # The last attempt has no retry to announce.
    assert caplog.text.count("Retrying") == 4


def test_transient_ssl_error_is_retried(monkeypatch):
    def flaky(attempt):
        if attempt < 3:
            raise requests.exceptions.SSLError("EOF occurred")
        return _Response()

    sent = _fake_network(monkeypatch, flaky)

    assert _send() == ({"id": "run-id"}, "link")
    assert len(sent) == 3


def test_requests_time_out_by_default(monkeypatch):
    sent = _fake_network(monkeypatch, lambda attempt: _Response())

    _send()
    _send(timeout=3.0)

    assert [kwargs["timeout"] for kwargs in sent] == [300.0, 3.0]
