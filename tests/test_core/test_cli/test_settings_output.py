import pytest
from typer.testing import CliRunner

from deepeval.cli.main import app


@pytest.mark.parametrize(
    "value",
    [
        "/tmp/[/INST]",
        "[bold]literal[/bold]",
        "[red]",
        "[link=x]y[/link]",
        "ordinary-folder",
        "results-:smile:",
    ],
)
def test_settings_list_displays_values_as_literal_text(monkeypatch, value):
    monkeypatch.setenv("COLUMNS", "200")
    runner = CliRunner()
    configured = runner.invoke(
        app,
        ["settings", "--set", f"DEEPEVAL_RESULTS_FOLDER={value}", "--quiet"],
    )
    assert configured.exit_code == 0

    result = runner.invoke(app, ["settings", "--list", "results_folder"])

    assert result.exit_code == 0, result.exception
    assert value in result.output


def test_settings_list_still_masks_secrets_containing_markup(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    runner = CliRunner()
    secret = "test-[/INST]-key"
    configured = runner.invoke(
        app, ["settings", "--set", f"ANTHROPIC_API_KEY={secret}", "--quiet"]
    )
    assert configured.exit_code == 0

    result = runner.invoke(app, ["settings", "--list", "anthropic_api_key"])

    assert result.exit_code == 0, result.exception
    assert "********" in result.output
    assert secret not in result.output
