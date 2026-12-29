import os
import tempfile
from pathlib import Path

import portalocker

import deepeval.test_run.test_run as tr_mod

from types import SimpleNamespace

from deepeval.test_case import LLMTestCase
from deepeval.test_run.test_run import TestRunManager, LLMApiTestCase
from tests.test_core.helpers import _make_fake_portalocker
from tests.test_core.stubs import RecordingPortalockerLock


def test_get_test_run_preserves_valid_instance_on_read_lock(tmp_path):
    p = tmp_path / "temp_test_run_data.json"
    p.write_text("{}")

    trm = TestRunManager()
    trm.save_to_disk = True
    trm.temp_file_path = str(p)

    trm.create_test_run(identifier="repro-2243")

    # Now simulate a read lock so get_test_run() hits LockException
    lock = portalocker.Lock(
        str(p), mode="w", flags=portalocker.LOCK_EX | portalocker.LOCK_NB
    )
    lock.acquire()
    try:
        out = trm.get_test_run(identifier="repro-2243")
        assert out is not None
    finally:
        lock.release()


def test_get_test_run_preserves_instance_when_file_missing(
    tmp_path, monkeypatch
):
    p = tmp_path / "missing.json"

    trm = TestRunManager()
    trm.save_to_disk = True
    trm.temp_file_path = str(p)

    trm.create_test_run(identifier="first-run")
    # simulate file vanished between create and read
    if os.path.exists(p):
        os.remove(p)

    out = trm.get_test_run(identifier="first-run")
    assert out is not None  # preserves in-memory object


def test_get_test_run_preserves_instance_on_malformed_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not valid json]")

    trm = TestRunManager()
    trm.save_to_disk = True
    trm.temp_file_path = str(p)

    trm.create_test_run(identifier="bad-json")

    out = trm.get_test_run(identifier="bad-json")
    assert out is not None


def test_update_test_run_falls_back_in_memory_on_read_failure(tmp_path):
    p = tmp_path / "run.json"

    trm = TestRunManager()
    trm.save_to_disk = True
    trm.temp_file_path = str(p)

    # create a valid run and write it to disk once
    trm.create_test_run(identifier="fallback")

    # corrupt the file so the subsequent read in update_test_run() JSON-decodes and fails
    p.write_text("{not valid json]")

    api_tc = LLMApiTestCase(
        name="t1",
        input="in",
        actual_output="out",
        order=0,
        metrics_data=[],
        trace=None,
    )
    llm_tc = LLMTestCase(input="in", actual_output="out")

    # this should hit the except branch and fall back to in-memory update
    trm.update_test_run(api_tc, llm_tc)

    out = trm.get_test_run()
    assert out is not None
    assert any(tc.name == "t1" for tc in out.test_cases)


def test_save_test_run_with_save_under_key_flushes_and_syncs(
    monkeypatch, tmp_path
):
    """
    When save_under_key is used, TestRunManager.save_test_run calls json.dump
    directly. We want to ensure that path flushes and fsyncs the file before releasing
    the portalocker lock.
    """
    # Patch portalocker inside the module under test
    monkeypatch.setattr(
        tr_mod, "portalocker", _make_fake_portalocker(), raising=False
    )

    # Track fsync calls
    fsync_calls: list[int] = []

    def fake_fsync(fd: int) -> None:
        fsync_calls.append(fd)

    monkeypatch.setattr(tr_mod.os, "fsync", fake_fsync)

    # Minimal "test_run" stub: only needs model_dump/dict for this path
    dummy_test_run = SimpleNamespace(
        model_dump=lambda **kwargs: {"foo": "bar"},
        dict=lambda **kwargs: {"foo": "bar"},
        save=lambda f: None,
    )

    # Minimal "self" stub: save_to_disk + test_run
    dummy_manager = SimpleNamespace(
        save_to_disk=True,
        test_run=dummy_test_run,
    )

    path = tmp_path / "run.json"

    # Call the real implementation as an unbound method
    TestRunManager.save_test_run(
        dummy_manager,
        str(path),
        save_under_key="wrapped_key",
    )

    f = RecordingPortalockerLock.last_file
    assert f is not None, "RecordingPortalockerLock did not capture a file"

    assert f.flushed, (
        "save_test_run(..., save_under_key=...) should call file.flush() "
        "after json.dump(...)"
    )
    assert (
        fsync_calls
    ), "save_test_run(..., save_under_key=...) should call os.fsync(file.fileno())"
    assert fsync_calls[-1] == f.fileno()


def test_save_test_run_uses_writable_dir_when_cwd_is_read_only(
    tmp_path, monkeypatch
):
    """Issue #975: evaluate() must not write the test-run scratch file into a
    read-only working directory (AWS Lambda). The manager must fall back to a
    writable temporary directory instead of raising OSError.
    """
    ro = tmp_path / "read_only_cwd"
    ro.mkdir()
    writable_tmp = tmp_path / "writable_tmp"
    writable_tmp.mkdir()

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(writable_tmp))
    monkeypatch.chdir(ro)
    ro.chmod(0o555)
    try:
        trm = TestRunManager()
        trm.save_to_disk = True
        trm.create_test_run(identifier="issue-975-lambda")

        saved = Path(trm.temp_file_path)
        assert saved.exists(), "scratch file was not written"
        assert (
            ro not in saved.parents
        ), f"scratch file {saved} still lands in the read-only cwd {ro}"
        assert saved.parent.parent == writable_tmp / "deepeval"
        assert len(saved.parent.name) == 8
    finally:
        ro.chmod(0o755)


def test_save_test_run_keeps_default_path_when_cwd_is_writable(
    tmp_path, monkeypatch
):
    """The fallback must be a strict superset: writable CWDs keep the
    `.deepeval/.temp_test_run_data.json` location."""
    monkeypatch.chdir(tmp_path)

    trm = TestRunManager()
    assert trm.temp_file_path == tr_mod.TEMP_FILE_PATH

    trm.save_to_disk = True
    trm.create_test_run(identifier="issue-975-writable")

    assert (tmp_path / ".deepeval" / ".temp_test_run_data.json").exists()


def test_cache_manager_uses_writable_dir_when_cwd_is_read_only(
    tmp_path, monkeypatch
):
    """The evaluate() path also reads/writes the cache file; it must follow the
    same writable fallback, otherwise evaluate() fails right after the
    test-run scratch file is fixed.
    """
    from deepeval.test_run.cache import TestRunCacheManager

    ro = tmp_path / "read_only_cwd"
    ro.mkdir()
    writable_tmp = tmp_path / "writable_tmp"
    writable_tmp.mkdir()

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(writable_tmp))
    monkeypatch.chdir(ro)
    ro.chmod(0o555)
    try:
        cache = TestRunCacheManager()
        cache.disable_write_cache = False
        assert (
            Path(cache.cache_file_name).parent.parent
            == writable_tmp / "deepeval"
        )

        cached = cache.get_cached_test_run()
        assert cached is not None
        assert Path(cache.cache_file_name).exists()
    finally:
        ro.chmod(0o755)


def test_evaluate_succeeds_in_read_only_cwd_with_confident_enabled(
    tmp_path, monkeypatch
):
    """Issue #975 end-to-end: with upload enabled, post_test_run() must also
    avoid writing .latest_test_run.json into the read-only working directory.
    """
    from unittest.mock import Mock

    from deepeval import evaluate
    from deepeval.evaluate.configs import (
        AsyncConfig,
        CacheConfig,
        DisplayConfig,
        ErrorConfig,
    )
    from deepeval.metrics import BaseMetric
    from deepeval.test_run.test_run import global_test_run_manager

    ro = tmp_path / "read_only_cwd"
    ro.mkdir()
    writable_tmp = tmp_path / "writable_tmp"
    writable_tmp.mkdir()

    api = Mock()
    api.send_request.return_value = (
        {"id": "run-id"},
        "https://example.invalid/r",
    )
    monkeypatch.setattr(tr_mod, "Api", Mock(return_value=api))
    monkeypatch.setattr(tr_mod, "open_browser", lambda _: None)
    monkeypatch.setenv("CONFIDENT_API_KEY", "test-key")
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(writable_tmp))
    monkeypatch.chdir(ro)
    ro.chmod(0o555)
    try:
        global_test_run_manager.reset()

        class LocalMetric(BaseMetric):
            def __init__(self):
                self.score = 1.0
                self.reason = "ok"
                self.success = True
                self.threshold = 0.5

            def measure(self, test_case):
                return True

            async def a_measure(self, test_case):
                return True

            def is_successful(self):
                return True

            @property
            def name(self):
                return "LocalMetric"

        result = evaluate(
            [LLMTestCase(input="hi", actual_output="hi")],
            [LocalMetric()],
            async_config=AsyncConfig(run_async=False),
            cache_config=CacheConfig(write_cache=True),
            display_config=DisplayConfig(
                show_indicator=False,
                print_results=False,
                inspect_after_run=False,
            ),
            error_config=ErrorConfig(),
        )

        assert result is not None
        assert api.send_request.called
        assert (
            global_test_run_manager.get_latest_test_run_link()
            == "https://example.invalid/r"
        )
    finally:
        ro.chmod(0o755)
        global_test_run_manager.reset()
