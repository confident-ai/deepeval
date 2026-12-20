from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepeval import sqlite_store
from deepeval.cli.main import app
from deepeval.test_run.test_run import TestRun as SavedTestRun


@pytest.mark.parametrize("identifier", ["run[/demo]", "[bold]run[/bold]"])
def test_inspect_list_displays_run_identifier_verbatim(
    tmp_path, monkeypatch, identifier
):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "runs.db"
    sqlite_store.write_test_run(
        SavedTestRun.model_validate({"identifier": identifier}), db_path
    )

    result = CliRunner().invoke(
        app, ["inspect", "--list", db_path.name], env={"COLUMNS": "120"}
    )

    assert result.exit_code == 0, result.output
    assert identifier in result.output


@pytest.mark.parametrize("has_runs", [False, True])
def test_inspect_list_displays_database_path_verbatim(
    tmp_path, monkeypatch, has_runs
):
    monkeypatch.chdir(tmp_path)
    relative_path = "runs[/demo]/storage.db"
    db_path = tmp_path / relative_path
    if has_runs:
        sqlite_store.write_test_run(
            SavedTestRun.model_validate({"identifier": "normal"}), db_path
        )
    else:
        with closing(sqlite_store.connect(db_path)):
            pass

    result = CliRunner().invoke(
        app, ["inspect", "--list", relative_path], env={"COLUMNS": "120"}
    )

    assert result.exit_code == 0, result.output
    assert str(Path(relative_path)) in result.output
    assert ("Open one with:" if has_runs else "contains no test runs") in (
        result.output
    )
