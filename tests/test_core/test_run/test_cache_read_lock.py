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


def test_cached_test_run_is_read_back_from_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    writer = cache_module.TestRunCacheManager()
    writer.disable_write_cache = False
    writer.create_cached_test_run()

    reader = cache_module.TestRunCacheManager()
    reader.disable_write_cache = False
    assert isinstance(reader.get_cached_test_run(), cache_module.CachedTestRun)
