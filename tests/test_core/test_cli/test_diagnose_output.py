import pytest
from typer.testing import CliRunner

from deepeval.cli.main import app as cli_app
from deepeval.config.settings import reset_settings


@pytest.fixture
def env():
    # Own MonkeyPatch: its changes are undone before Settings is rebuilt.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("COLUMNS", "200")
        yield mp
    reset_settings(reload_dotenv=False)


def _diagnose(env, values):
    for name, value in values.items():
        env.setenv(name, value)
    reset_settings(reload_dotenv=False)
    return CliRunner().invoke(cli_app, ["diagnose"])


def test_diagnose_shows_configured_values_as_literal_text(env, tmp_path):
    # APP_ENV picks the dotenv file, whose name is shown as a source.
    (tmp_path / "cfg[green]").mkdir()
    (tmp_path / "cfg[green]" / ".env.[red]qa").write_text(
        "OPENAI_MODEL_NAME=x[/INST]\n"
    )
    values = {
        "ENV_DIR_PATH": "cfg[green]",
        "APP_ENV": "[red]qa",
        "OPENAI_MODEL_NAME": "x[/INST]",
        "DEEPEVAL_TTS_MODEL": "tts[/b]",
        "DEEPEVAL_RESULTS_FOLDER": "runs[/dim]",
        "DEEPEVAL_DEFAULT_SAVE": "dotenv:[bold]save.env",
        "CONFIDENT_BASE_URL": "https://example.com/[red]api",
        "CONFIDENT_OTEL_URL": "https://otel.example.com/[red]v1",
    }

    result = _diagnose(env, values)

    assert result.exit_code == 0, result.exception
    for expected in (*values.values(), ".env.[red]qa"):
        assert expected in result.output


def test_diagnose_shows_flagged_otel_url_as_literal_text(env):
    # A US OTEL host with an EU data region marks the OTEL row with ⚠.
    result = _diagnose(
        env,
        {
            "CONFIDENT_REGION": "EU",
            "CONFIDENT_OTEL_URL": "https://otel.confident-ai.com/[red]v1",
        },
    )

    assert result.exit_code == 0, result.exception
    assert "https://otel.confident-ai.com/[red]v1 ⚠" in result.output
