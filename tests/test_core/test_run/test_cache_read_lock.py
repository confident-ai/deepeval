import portalocker
import pytest

from deepeval import utils
from deepeval.test_run import cache as cache_module


@pytest.mark.parametrize(
    ("shared_supported", "expected"),
    [
        (True, portalocker.LOCK_SH | portalocker.LOCK_NB),
        (False, portalocker.LOCK_EX | portalocker.LOCK_NB),
    ],
)
def test_get_read_lock_flags(monkeypatch, shared_supported, expected):
    monkeypatch.setattr(
        utils, "_shared_locks_supported", lambda: shared_supported
    )
    assert utils.get_read_lock_flags() == expected


@pytest.mark.parametrize(
    ("os_name", "win32file_spec", "expected"),
    [
        ("posix", None, True),
        ("nt", None, False),
        ("nt", object(), True),
    ],
)
def test_shared_locks_supported(monkeypatch, os_name, win32file_spec, expected):
    with monkeypatch.context() as m:
        m.setattr(utils.os, "name", os_name)
        m.setattr(
            utils.importlib.util, "find_spec", lambda name: win32file_spec
        )
        supported = utils._shared_locks_supported()
    assert supported is expected


def test_cached_test_run_is_read_back_with_exclusive_lock(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils, "_shared_locks_supported", lambda: False)
    writer = cache_module.TestRunCacheManager()
    writer.disable_write_cache = False
    writer.create_cached_test_run()

    reader = cache_module.TestRunCacheManager()
    reader.disable_write_cache = False
    assert isinstance(reader.get_cached_test_run(), cache_module.CachedTestRun)


def test_cached_test_run_is_read_back_from_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    writer = cache_module.TestRunCacheManager()
    writer.disable_write_cache = False
    writer.create_cached_test_run()

    reader = cache_module.TestRunCacheManager()
    reader.disable_write_cache = False
    assert isinstance(reader.get_cached_test_run(), cache_module.CachedTestRun)
