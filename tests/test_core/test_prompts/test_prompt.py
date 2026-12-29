import types

import pytest

from tests.test_core.stubs import RecordingPortalockerLock
import deepeval.prompt.prompt as prompt_mod
from tests.test_core.helpers import _make_fake_portalocker


@pytest.mark.parametrize(
    "cache_key_attr", ["VERSION_CACHE_KEY", "LABEL_CACHE_KEY"]
)
def test_write_to_cache_flushes_and_syncs(
    monkeypatch, tmp_path, cache_key_attr
):
    """
    Ensure Prompt._write_to_cache flushes and fsyncs after json.dump.

    This specifically protects against truncated JSON when multiple processes
    write to prompt cache on network filesystems.
    """

    fake_portalocker = _make_fake_portalocker()
    monkeypatch.setattr(
        prompt_mod, "portalocker", fake_portalocker, raising=False
    )

    # Use a temp directory for the cache path
    cache_path = tmp_path / "prompt_cache.json"
    monkeypatch.setattr(
        prompt_mod, "CACHE_FILE_NAME", str(cache_path), raising=False
    )
    monkeypatch.setattr(prompt_mod, "HIDDEN_DIR", str(tmp_path), raising=False)

    # Track fsync calls inside this module
    fsync_calls = []

    def fake_fsync(fd):
        fsync_calls.append(fd)

    monkeypatch.setattr(prompt_mod.os, "fsync", fake_fsync)

    # We don't need a real Prompt instance, just something with .alias
    dummy_self = types.SimpleNamespace(alias="my-alias")

    # Get the cache key constant (VERSION_CACHE_KEY or LABEL_CACHE_KEY)
    cache_key = getattr(prompt_mod, cache_key_attr)

    # Call the real method implementation, bound to our dummy object
    prompt_mod.Prompt._write_to_cache(
        dummy_self, cache_key=cache_key, hash="bab04ce"
    )

    # Assert file was flushed and synced
    f = RecordingPortalockerLock.last_file
    assert f is not None, "RecordingPortalockerLock did not capture a file"
    assert (
        f.flushed
    ), "Prompt._write_to_cache should call f.flush() after json.dump"
    assert (
        fsync_calls
    ), "Prompt._write_to_cache should call os.fsync(f.fileno())"
    assert fsync_calls[-1] == f.fileno()


def test_push_keeps_prompt_interpolation_type_when_not_given():
    from unittest import mock

    from deepeval.prompt import Prompt
    from deepeval.prompt.api import PromptInterpolationType

    prompt = Prompt(
        alias="greet",
        text_template="Hi {{name}}",
        interpolation_type=PromptInterpolationType.MUSTACHE,
    )
    with mock.patch("deepeval.prompt.prompt.Api") as api, mock.patch.object(
        Prompt, "_get_commits", return_value=[mock.Mock(hash="h")]
    ):
        api.return_value.send_request.return_value = (
            {"promptId": "id"},
            "link",
        )
        prompt.push(_verbose=False)
        body = api.return_value.send_request.call_args.kwargs["body"]

    assert body["interpolationType"] == "MUSTACHE"
    assert prompt.interpolation_type == PromptInterpolationType.MUSTACHE
    assert prompt.interpolate(name="Ada") == "Hi Ada"
