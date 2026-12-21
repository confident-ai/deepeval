import atexit
import gc
import json
import weakref
from unittest.mock import MagicMock

import deepeval.test_run.stream as stream_mod
import deepeval.test_run.test_run as tr_mod
from deepeval.confident.api import Endpoints
from deepeval.test_run.stream import TestRunStream
from deepeval.test_run.test_run import TestRun, TestRunManager


class _FakeApi:
    def __init__(self, complete_link=None):
        self.complete_link = complete_link

    def send_request(
        self,
        method,
        endpoint,
        body=None,
        params=None,
        url_params=None,
        timeout=None,
    ):
        if endpoint == Endpoints.TEST_RUN_STREAM_ENDPOINT:
            return {"id": "run-1"}, self.complete_link
        if endpoint == Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT:
            return {
                "id": "run-1",
                "missingTestCaseUuids": [],
            }, self.complete_link
        return {"id": "run-1"}, self.complete_link


def test_closed_stream_unregisters_atexit_and_can_be_garbage_collected(
    monkeypatch,
):
    unregistered = []
    real_unregister = atexit.unregister

    def _tracking_unregister(fn):
        unregistered.append(fn)
        return real_unregister(fn)

    monkeypatch.setattr(
        stream_mod,
        "Api",
        lambda: _FakeApi(complete_link="https://example.test/run-1"),
    )
    monkeypatch.setattr(stream_mod.atexit, "unregister", _tracking_unregister)

    stream = TestRunStream.start(identifier="gc-test")
    assert stream.wait_until_started() == "run-1"
    stream_ref = weakref.ref(stream)

    stream.close()
    assert any(
        getattr(fn, "__self__", None) is stream
        and getattr(fn, "__name__", None) == "_at_exit"
        for fn in unregistered
    )

    unregistered.clear()
    del stream
    gc.collect()
    assert stream_ref() is None


def test_finish_stream_skips_announcement_and_clears_stale_link_when_link_is_empty(
    monkeypatch, tmp_path
):
    latest_link_file = tmp_path / ".latest_test_run.json"
    latest_link_file.write_text(
        json.dumps(
            {tr_mod.LATEST_TEST_RUN_LINK_KEY: "https://example.test/old"}
        )
    )
    monkeypatch.setattr(
        tr_mod, "LATEST_TEST_RUN_FILE_PATH", str(latest_link_file)
    )

    manager = TestRunManager()
    assert manager.get_latest_test_run_link() == "https://example.test/old"

    stream = MagicMock()
    stream.complete.return_value = (None, "run-1")
    manager.stream = stream

    announce = MagicMock()
    monkeypatch.setattr(manager, "_announce_uploaded_test_run", announce)

    test_run = TestRun(identifier="no-link-run", testCases=[])
    result = manager._finish_stream(test_run)

    assert result == (None, "run-1")
    announce.assert_not_called()
    assert not latest_link_file.exists()
    assert manager.get_latest_test_run_link() is None


def test_finish_stream_announces_when_link_is_present(monkeypatch):
    manager = TestRunManager()
    stream = MagicMock()
    stream.complete.return_value = ("https://example.test/run-1", "run-1")
    manager.stream = stream

    announce = MagicMock()
    monkeypatch.setattr(manager, "_announce_uploaded_test_run", announce)

    test_run = TestRun(identifier="with-link-run", testCases=[])
    result = manager._finish_stream(test_run)

    assert result == ("https://example.test/run-1", "run-1")
    announce.assert_called_once_with("https://example.test/run-1")
