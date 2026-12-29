from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from deepeval.cli.main import app
from deepeval.cli.test import command


@pytest.fixture
def cached_run_files(hidden_store_dir):
    paths = [Path(command.TEMP_FILE_PATH), Path(command.TEMP_CACHE_FILE_NAME)]
    for path in paths:
        path.write_bytes(b'{"previous": "cached run"}\n')
    return paths


@pytest.mark.parametrize(
    "target", ["missing.py", "missing_directory", "missing.py::test_case"]
)
def test_invalid_test_path_preserves_cached_run_files(
    cached_run_files, monkeypatch, target
):
    before = {path: path.read_bytes() for path in cached_run_files}
    pytest_main = Mock(return_value=0)
    reset = Mock()
    monkeypatch.setattr(command.pytest, "main", pytest_main)
    monkeypatch.setattr(command.global_test_run_manager, "reset", reset)

    result = CliRunner().invoke(app, ["test", "run", target])

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert "neither a valid file nor a directory" in str(result.exception)
    assert {path: path.read_bytes() for path in cached_run_files} == before
    pytest_main.assert_not_called()
    reset.assert_not_called()


@pytest.mark.parametrize("target_kind", ["file", "directory", "node_id"])
@pytest.mark.parametrize("pytest_exit_code", [0, 1])
def test_valid_test_path_clears_cached_files_before_pytest(
    tmp_path, cached_run_files, monkeypatch, target_kind, pytest_exit_code
):
    if target_kind == "directory":
        target = tmp_path / "cases"
        target.mkdir()
        target = str(target)
    else:
        target = tmp_path / "judgment_eval.py"
        target.write_text(
            "def test_local():\n    assert True\n", encoding="utf-8"
        )
        target = str(target)
        if target_kind == "node_id":
            target += "::test_local"

    def run_pytest(args):
        assert all(not path.exists() for path in cached_run_files)
        assert args[0] == target
        assert ["-p", "deepeval"] == args[-2:]
        return pytest_exit_code

    pytest_main = Mock(side_effect=run_pytest)
    reset = Mock()
    wrap_up = Mock(return_value=None)
    end_hook = Mock()
    monkeypatch.setattr(command.pytest, "main", pytest_main)
    monkeypatch.setattr(command.global_test_run_manager, "reset", reset)
    monkeypatch.setattr(
        command.global_test_run_manager, "wrap_up_test_run", wrap_up
    )
    monkeypatch.setattr(command, "invoke_test_run_end_hook", end_hook)

    result = CliRunner().invoke(app, ["test", "run", target])

    assert result.exit_code == pytest_exit_code, result.exception
    pytest_main.assert_called_once()
    reset.assert_called_once()
    wrap_up.assert_called_once()
    end_hook.assert_called_once()
