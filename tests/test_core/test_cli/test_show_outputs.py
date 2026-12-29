from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console
from typer.testing import CliRunner

from deepeval.cli.main import app
from deepeval.cli.test import command
from deepeval.test_run import test_run as runs


def _render(monkeypatch, **kwargs):
    stream = StringIO()
    console = Console(file=stream, width=200)
    monkeypatch.setattr(runs, "print", console.print)
    run = runs.TestRun.model_validate(
        {
            "testCases": [
                {
                    "name": "first",
                    "input": "q",
                    "actualOutput": "[bold]actual[/bold]",
                    "expectedOutput": "expected",
                    "metricsData": [],
                    "success": False,
                },
                {
                    "name": "second",
                    "input": "q",
                    "actualOutput": "other",
                    "metricsData": [],
                    "success": True,
                },
            ]
        }
    )
    runs.TestRunManager().display_results_table(run, **kwargs)
    return stream.getvalue()


def test_outputs_are_hidden_by_default(monkeypatch):
    text = _render(monkeypatch, display=runs.TestRunResultDisplay.ALL)
    assert "Actual output" not in text
    assert "[bold]actual[/bold]" not in text


def test_requested_outputs_are_literal_and_respect_display_filter(monkeypatch):
    text = _render(
        monkeypatch,
        display=runs.TestRunResultDisplay.FAILING,
        show_outputs=True,
    )
    assert "Actual output" in text
    assert "Expected output" in text
    assert "[bold]actual[/bold]" in text
    assert "expected" in text
    assert "other" not in text


def test_output_columns_allow_missing_reference(monkeypatch):
    text = _render(
        monkeypatch, display=runs.TestRunResultDisplay.ALL, show_outputs=True
    )
    assert "other" in text
    assert "None" not in text


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_consumes_show_outputs_flag(monkeypatch, tmp_path, enabled):
    path = tmp_path / "test_example.py"
    path.touch()
    manager = Mock()
    manager.wait_for_stream.return_value = None
    manager.wrap_up_test_run.return_value = None
    pytest_main = Mock(return_value=0)
    monkeypatch.setattr(command, "global_test_run_manager", manager)
    monkeypatch.setattr(command.pytest, "main", pytest_main)
    save_args = Mock()
    monkeypatch.setattr(command, "save_test_run_args", save_args)
    monkeypatch.setattr(command, "print_link_ci_hint", Mock())
    monkeypatch.setattr(command, "is_in_ci_env", lambda: False)
    args = ["test", "run", str(path)]
    if enabled:
        args.append("--show-outputs")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.exception
    assert "--show-outputs" not in pytest_main.call_args.args[0]
    assert "--show-outputs" not in save_args.call_args.args[0]
    assert manager.wrap_up_test_run.call_args.args[-1] is enabled
