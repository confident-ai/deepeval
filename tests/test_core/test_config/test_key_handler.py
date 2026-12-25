"""The settings in `.deepeval/.deepeval` survive failed writes and bad JSON."""

import errno
import json
import os
import stat
from pathlib import Path

import pytest

from deepeval.config.settings import get_settings
from deepeval.key_handler import KEY_FILE_HANDLER, KeyValues, ModelKeyValues

STORED = {"confident_region": "EU", "USE_LOCAL_MODEL": "YES"}
INVALID = '{"confident_region": "EU", "USE_LOCAL_MODEL": "YES",}'

posix_only = pytest.mark.skipif(
    os.name == "nt", reason="needs POSIX modes and symlinks"
)


@pytest.fixture
def key_file(hidden_store_dir: Path) -> Path:
    path = hidden_store_dir / ".deepeval"
    path.write_text(json.dumps(STORED))
    return path


def _write():
    KEY_FILE_HANDLER.write_key(KeyValues.DEEPEVAL_LOCAL_STORE, "sqlite")


def _remove():
    KEY_FILE_HANDLER.remove_key(ModelKeyValues.USE_LOCAL_MODEL)


def _refuse(*args):
    raise OSError(errno.EBUSY, "Device or resource busy")


@pytest.mark.parametrize("update", [_write, _remove])
def test_failed_write_keeps_stored_settings(key_file, monkeypatch, update):
    def fill_the_disk(data, file, **kwargs):
        file.write('{"confident_')
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(json, "dump", fill_the_disk)
    with pytest.raises(OSError, match="No space left"):
        update()

    assert key_file.read_text() == json.dumps(STORED)
    assert os.listdir(key_file.parent) == [key_file.name]


@pytest.mark.parametrize("update", [_write, _remove])
def test_invalid_file_is_moved_aside_not_overwritten(key_file, capsys, update):
    key_file.write_text(INVALID)

    update()

    backup = key_file.with_name(".deepeval.corrupt")
    assert backup.exists() and backup.read_text() == INVALID
    assert backup.name in capsys.readouterr().err


@pytest.mark.parametrize("replaceable", [True, False])
def test_write_after_an_invalid_file_starts_a_new_one(
    key_file, monkeypatch, replaceable
):
    if not replaceable:
        monkeypatch.setattr(os, "replace", _refuse)
    key_file.write_text(INVALID)
    _write()
    assert json.loads(key_file.read_text()) == {"local_store": "sqlite"}


@pytest.mark.parametrize("text", ["", "\n"])
def test_empty_file_counts_as_no_settings(key_file, text):
    key_file.write_text(text)
    _write()
    assert json.loads(key_file.read_text()) == {"local_store": "sqlite"}
    assert os.listdir(key_file.parent) == [key_file.name]


def test_invalid_file_is_reported_once_when_settings_load(key_file, capsys):
    key_file.write_text(INVALID)

    assert get_settings().CONFIDENT_REGION is None
    get_settings()

    assert capsys.readouterr().err.count("not valid JSON") == 1


@pytest.mark.parametrize("refused", ["replace", "chown"])
def test_update_when_the_file_cannot_be_replaced(
    key_file, monkeypatch, refused
):
    # As with a file that is bind-mounted into a container, open in another
    # process on Windows, or owned by another user.
    monkeypatch.setattr(os, refused, _refuse, raising=False)
    inode = key_file.stat().st_ino
    _write()

    assert json.loads(key_file.read_text()) == {
        **STORED,
        "local_store": "sqlite",
    }
    assert key_file.stat().st_ino == inode
    assert os.listdir(key_file.parent) == [key_file.name]


@posix_only
def test_update_in_a_read_only_directory(key_file):
    key_file.parent.chmod(0o555)
    if os.access(key_file.parent, os.W_OK):
        pytest.skip("root can write to any directory")
    _write()
    assert json.loads(key_file.read_text())["local_store"] == "sqlite"


@posix_only
@pytest.mark.parametrize("mode", [0o600, 0o644])
def test_update_keeps_the_file_mode(key_file, mode):
    key_file.chmod(mode)
    _write()
    assert stat.S_IMODE(key_file.stat().st_mode) == mode


@posix_only
@pytest.mark.parametrize("text", [json.dumps(STORED), INVALID])
def test_update_follows_a_symlink(key_file, tmp_path, text):
    shared = tmp_path / "shared.json"
    shared.write_text(text)
    key_file.unlink()
    key_file.symlink_to(shared)

    _write()

    assert key_file.is_symlink()
    assert json.loads(shared.read_text())["local_store"] == "sqlite"
