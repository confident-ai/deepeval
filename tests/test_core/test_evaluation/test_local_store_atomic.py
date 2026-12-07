import json
from pathlib import Path

import pytest

from deepeval.evaluate.local_store import _dump
from deepeval.test_run.test_run import TestRun as Run


@pytest.mark.parametrize("existing", [False, True])
def test_failed_serialization_preserves_the_previous_snapshot(
    tmp_path, existing
):
    target = tmp_path / "snapshots"
    target.mkdir()
    path = target / "run.json"
    previous = '{"identifier": "previous"}'
    if existing:
        path.write_text(previous, encoding="utf-8")
    run = Run(hyperparameters={"metadata": {(1, 2): "invalid JSON key"}})

    with pytest.raises(TypeError):
        _dump(run, path)

    if existing:
        assert path.read_text(encoding="utf-8") == previous
    else:
        assert not path.exists()
    assert set(target.iterdir()) == ({path} if existing else set())


def test_successful_snapshot_replaces_the_previous_run(tmp_path):
    target = tmp_path / "snapshots"
    target.mkdir()
    path = target / "run.json"
    path.write_text('{"identifier": "previous"}', encoding="utf-8")
    _dump(Run(identifier="new", hyperparameters={"temperature": 0}), path)
    assert json.loads(path.read_text(encoding="utf-8"))["identifier"] == "new"
    assert set(target.iterdir()) == {path}


@pytest.mark.parametrize("existing", [False, True])
def test_failed_replacement_cleans_up_the_written_temporary_file(
    tmp_path, monkeypatch, existing
):
    target = tmp_path / "snapshots"
    target.mkdir()
    path = target / "run.json"
    previous = '{"identifier": "previous"}'
    if existing:
        path.write_text(previous, encoding="utf-8")

    def fail_replace(source, destination):
        assert destination == path
        assert (
            json.loads(Path(source).read_text(encoding="utf-8"))["identifier"]
            == "new"
        )
        raise OSError("replace failed")

    monkeypatch.setattr(
        "deepeval.evaluate.local_store.os.replace", fail_replace
    )
    with pytest.raises(OSError, match="replace failed"):
        _dump(Run(identifier="new"), path)

    if existing:
        assert path.read_text(encoding="utf-8") == previous
    else:
        assert not path.exists()
    assert set(target.iterdir()) == ({path} if existing else set())
