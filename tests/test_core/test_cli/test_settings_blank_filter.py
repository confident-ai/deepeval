import pytest
from typer.testing import CliRunner

from deepeval.cli.main import app
from deepeval.config.settings import get_settings


def configure_settings(runner, save_args):
    result = runner.invoke(
        app,
        [
            "settings",
            "--set",
            "LOCAL_MODEL_NAME=working-model",
            "--set",
            "LOCAL_MODEL_BASE_URL=http://localhost:1234/v1",
            "--set",
            "OPENAI_MODEL_NAME=other-model",
            *save_args,
        ],
    )
    assert result.exit_code == 0, result.output


def snapshot(paths):
    return {
        path: path.read_bytes() if path.exists() else None for path in paths
    }


@pytest.mark.parametrize("query", ["", " ", "\t\n"])
@pytest.mark.parametrize("save_dotenv", [False, True])
def test_blank_unset_filter_rejects_without_changing_settings(
    hidden_store_dir, env_path, query, save_dotenv
):
    runner = CliRunner()
    save_args = ["--save", f"dotenv:{env_path}"] if save_dotenv else []
    configure_settings(runner, save_args)
    paths = [hidden_store_dir / ".deepeval", env_path]
    before = snapshot(paths)

    result = runner.invoke(app, ["settings", "--unset", query, *save_args])

    assert result.exit_code == 2
    assert "No settings matched" in result.output
    assert get_settings().LOCAL_MODEL_NAME == "working-model"
    assert get_settings().OPENAI_MODEL_NAME == "other-model"
    assert snapshot(paths) == before


@pytest.mark.parametrize("query", ["", " "])
def test_blank_set_key_rejects_without_changing_settings(
    hidden_store_dir, env_path, query
):
    runner = CliRunner()
    save_args = ["--save", f"dotenv:{env_path}"]
    configure_settings(runner, save_args)
    paths = [hidden_store_dir / ".deepeval", env_path]
    before = snapshot(paths)

    result = runner.invoke(app, ["settings", "--set", f"{query}=replacement"])

    assert result.exit_code == 2
    assert "Unknown setting" in result.output
    assert get_settings().LOCAL_MODEL_NAME == "working-model"
    assert snapshot(paths) == before


@pytest.mark.parametrize("query", [None, "", "   "])
def test_listing_settings_with_no_nonblank_filter_does_not_mutate(
    hidden_store_dir, env_path, query
):
    runner = CliRunner()
    configure_settings(runner, [])
    paths = [hidden_store_dir / ".deepeval", env_path]
    before = snapshot(paths)
    args = ["settings", "--list"]
    if query is not None:
        args.append(query)

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert get_settings().LOCAL_MODEL_NAME == "working-model"
    assert snapshot(paths) == before


@pytest.mark.parametrize(
    "query,expected_url",
    [
        ("  LoCaL-MoDeL-NaMe  ", "http://localhost:1234/v1"),
        ("  LoCaL-MoDeL  ", None),
    ],
)
def test_nonblank_exact_and_partial_unset_filters_keep_their_scope(
    query, expected_url, env_path
):
    runner = CliRunner()
    save_args = ["--save", f"dotenv:{env_path}"]
    configure_settings(runner, save_args)

    result = runner.invoke(app, ["settings", "--unset", query, *save_args])

    assert result.exit_code == 0, result.output
    assert get_settings().LOCAL_MODEL_NAME is None
    url = get_settings().LOCAL_MODEL_BASE_URL
    assert (str(url) if url is not None else None) == expected_url
    assert get_settings().OPENAI_MODEL_NAME == "other-model"
