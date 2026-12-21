import os
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from deepeval.cli.test import command as test_command
from deepeval.test_run.stream import TEST_RUN_STREAM_ID_ENV_VAR


def _patch_cli_run_dependencies(
    monkeypatch,
    tmp_path,
    *,
    owns_stream: bool = True,
    stream_id: str | None = "stream-run-123",
    pytest_main_fn=None,
):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_ok():\n    assert True\n")

    manager = MagicMock()
    manager.start_stream.return_value = owns_stream
    manager.wait_for_stream.return_value = stream_id

    monkeypatch.setattr(test_command, "global_test_run_manager", manager)
    monkeypatch.setattr(test_command, "invoke_test_run_end_hook", MagicMock())
    monkeypatch.setattr(test_command, "delete_file_if_exists", MagicMock())
    monkeypatch.setattr(
        test_command.pytest,
        "main",
        pytest_main_fn or (lambda args: 0),
    )
    return test_file, manager


def test_run_clears_stream_env_var_after_completion(monkeypatch, tmp_path):
    monkeypatch.delenv(TEST_RUN_STREAM_ID_ENV_VAR, raising=False)
    observed_during_pytest = []

    def _fake_pytest_main(args):
        observed_during_pytest.append(
            os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR)
        )
        return 0

    test_file, manager = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=True,
        stream_id="stream-run-123",
        pytest_main_fn=_fake_pytest_main,
    )

    result = CliRunner().invoke(
        test_command.app, [str(test_file)], catch_exceptions=False
    )

    assert result.exit_code == 0
    assert observed_during_pytest == ["stream-run-123"]
    assert TEST_RUN_STREAM_ID_ENV_VAR not in os.environ
    manager.wrap_up_test_run.assert_called_once()
    manager.end_interrupted_stream.assert_not_called()


def test_run_restores_preexisting_stream_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv(TEST_RUN_STREAM_ID_ENV_VAR, "outer-stream-id")
    observed_during_pytest = []

    def _fake_pytest_main(args):
        observed_during_pytest.append(
            os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR)
        )
        return 0

    test_file, _ = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=True,
        stream_id="inner-stream-id",
        pytest_main_fn=_fake_pytest_main,
    )

    result = CliRunner().invoke(
        test_command.app, [str(test_file)], catch_exceptions=False
    )

    assert result.exit_code == 0
    assert observed_during_pytest == ["inner-stream-id"]
    assert os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR) == "outer-stream-id"


def test_run_ends_owned_stream_and_restores_env_on_keyboard_interrupt(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(TEST_RUN_STREAM_ID_ENV_VAR, raising=False)
    exc = KeyboardInterrupt()

    def _raising_pytest_main(args):
        assert os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR) == "stream-run-err"
        raise exc

    test_file, manager = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=True,
        stream_id="stream-run-err",
        pytest_main_fn=_raising_pytest_main,
    )

    result = CliRunner().invoke(
        test_command.app, [str(test_file)], catch_exceptions=False
    )

    assert result.exit_code != 0
    assert TEST_RUN_STREAM_ID_ENV_VAR not in os.environ
    manager.end_interrupted_stream.assert_called_once_with(exc)
    manager.wrap_up_test_run.assert_not_called()


def test_run_ends_owned_stream_and_restores_env_on_runtime_error(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(TEST_RUN_STREAM_ID_ENV_VAR, raising=False)
    exc = RuntimeError("pytest crashed")

    def _raising_pytest_main(args):
        assert os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR) == "stream-run-err"
        raise exc

    test_file, manager = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=True,
        stream_id="stream-run-err",
        pytest_main_fn=_raising_pytest_main,
    )

    with pytest.raises(RuntimeError):
        CliRunner().invoke(
            test_command.app, [str(test_file)], catch_exceptions=False
        )

    assert TEST_RUN_STREAM_ID_ENV_VAR not in os.environ
    manager.end_interrupted_stream.assert_called_once_with(exc)
    manager.wrap_up_test_run.assert_not_called()


def test_run_does_not_end_unowned_stream_on_exception(monkeypatch, tmp_path):
    monkeypatch.delenv(TEST_RUN_STREAM_ID_ENV_VAR, raising=False)
    err = RuntimeError("boom")

    def _raising_pytest_main(args):
        raise err

    test_file, manager = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=False,
        stream_id="shared-stream-id",
        pytest_main_fn=_raising_pytest_main,
    )

    with pytest.raises(RuntimeError):
        CliRunner().invoke(
            test_command.app, [str(test_file)], catch_exceptions=False
        )

    assert TEST_RUN_STREAM_ID_ENV_VAR not in os.environ
    manager.end_interrupted_stream.assert_not_called()


def test_run_ends_owned_stream_on_wait_for_stream_keyboard_interrupt(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(TEST_RUN_STREAM_ID_ENV_VAR, "outer-stream-id")
    exc = KeyboardInterrupt()
    pytest_main = MagicMock(return_value=0)

    test_file, manager = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=True,
        stream_id="stream-run-startup",
        pytest_main_fn=pytest_main,
    )
    manager.wait_for_stream.side_effect = exc

    result = CliRunner().invoke(
        test_command.app, [str(test_file)], catch_exceptions=False
    )

    assert result.exit_code != 0
    pytest_main.assert_not_called()
    assert os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR) == "outer-stream-id"
    manager.end_interrupted_stream.assert_called_once_with(exc)
    manager.wrap_up_test_run.assert_not_called()


def test_run_ends_owned_stream_on_wait_for_stream_runtime_error(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(TEST_RUN_STREAM_ID_ENV_VAR, raising=False)
    exc = RuntimeError("stream startup failed")
    pytest_main = MagicMock(return_value=0)

    test_file, manager = _patch_cli_run_dependencies(
        monkeypatch,
        tmp_path,
        owns_stream=True,
        stream_id="stream-run-startup",
        pytest_main_fn=pytest_main,
    )
    manager.wait_for_stream.side_effect = exc

    with pytest.raises(RuntimeError):
        CliRunner().invoke(
            test_command.app, [str(test_file)], catch_exceptions=False
        )

    pytest_main.assert_not_called()
    assert TEST_RUN_STREAM_ID_ENV_VAR not in os.environ
    manager.end_interrupted_stream.assert_called_once_with(exc)
    manager.wrap_up_test_run.assert_not_called()
