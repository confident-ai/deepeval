from pathlib import Path
import tempfile
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from deepeval import evaluate
from deepeval.cli.main import app
from deepeval.config.settings import get_settings, reset_settings
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.inspect.loader import summarize_test_run
from deepeval.metrics import ExactMatchMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run.test_run import LATEST_FULL_TEST_RUN_FILE_PATH


@pytest.fixture(params=["variable", "tilde"])
def configured_results_folder(request, monkeypatch, tmp_path):
    if request.param == "variable":
        folder = tmp_path / "results"
        folder.mkdir()
        monkeypatch.setenv("DEEPEVAL_INSPECT_TEST_PARENT", str(tmp_path))
        monkeypatch.setenv(
            "DEEPEVAL_RESULTS_FOLDER", "$DEEPEVAL_INSPECT_TEST_PARENT/results"
        )
        reset_settings(reload_dotenv=False)
        yield folder
    else:
        with tempfile.TemporaryDirectory(
            prefix=".deepeval-inspect-test-", dir=Path.home()
        ) as directory:
            folder = Path(directory)
            monkeypatch.setenv("DEEPEVAL_RESULTS_FOLDER", f"~/{folder.name}")
            reset_settings(reload_dotenv=False)
            yield folder


def make_run(folder, filename="test_run_20261204_010101.json"):
    path = folder / filename
    path.write_text("{}", encoding="utf-8")
    return path


def tui_mock(monkeypatch):
    launch = Mock()
    monkeypatch.setattr("deepeval.inspect.run_inspect", launch)
    return launch


def test_inspect_uses_the_expanded_results_setting(
    configured_results_folder, monkeypatch
):
    folder = configured_results_folder
    path = make_run(folder)
    assert get_settings().DEEPEVAL_RESULTS_FOLDER == folder
    launch = tui_mock(monkeypatch)

    result = CliRunner().invoke(app, ["inspect"])

    assert result.exit_code == 0, result.output
    launch.assert_called_once_with(str(path))


@pytest.mark.parametrize("override", ["path", "folder"])
def test_explicit_inspect_path_or_folder_takes_precedence(
    configured_results_folder, tmp_path, monkeypatch, override
):
    make_run(configured_results_folder)
    explicit_folder = tmp_path / "explicit"
    explicit_folder.mkdir()
    path = make_run(explicit_folder)
    launch = tui_mock(monkeypatch)
    args = (
        ["inspect", str(path)]
        if override == "path"
        else ["inspect", "--folder", str(explicit_folder)]
    )

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    launch.assert_called_once_with(str(path))


def test_inspect_keeps_the_default_rolling_run_when_no_folder_is_set(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("DEEPEVAL_RESULTS_FOLDER", raising=False)
    reset_settings(reload_dotenv=False)
    path = Path(LATEST_FULL_TEST_RUN_FILE_PATH)
    path.parent.mkdir(exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    launch = tui_mock(monkeypatch)

    result = CliRunner().invoke(app, ["inspect"])

    assert result.exit_code == 0, result.output
    launch.assert_called_once_with(str(path))


def test_inspect_empty_configured_folder_keeps_the_existing_error(
    configured_results_folder, monkeypatch
):
    launch = tui_mock(monkeypatch)

    result = CliRunner().invoke(app, ["inspect"])

    assert result.exit_code == 2
    assert "No saved test run found" in result.output
    launch.assert_not_called()


@pytest.mark.parametrize("store", ["json", "sqlite"])
def test_evaluate_saves_where_inspect_looks(
    configured_results_folder, monkeypatch, store
):
    monkeypatch.setenv("DEEPEVAL_LOCAL_STORE", store)
    launch = tui_mock(monkeypatch)

    evaluation = evaluate(
        [
            LLMTestCase(
                input="Say hello",
                actual_output="Hello",
                expected_output="Hello",
            )
        ],
        [ExactMatchMetric()],
        async_config=AsyncConfig(run_async=False),
        cache_config=CacheConfig(write_cache=False),
        display_config=DisplayConfig(
            show_indicator=False, print_results=False, inspect_after_run=False
        ),
    )
    assert evaluation.test_results[0].success is True

    result = CliRunner().invoke(app, ["inspect"])

    assert result.exit_code == 0, result.output
    launch.assert_called_once()
    source = Path(launch.call_args.args[0])
    assert source.parent == configured_results_folder
    assert source.is_file()
    summary = summarize_test_run(source)
    assert summary is not None
    assert summary["test_passed"] == 1
    if store == "sqlite":
        assert source.name == "deepeval.db"
    else:
        assert source.name.startswith("test_run_")
