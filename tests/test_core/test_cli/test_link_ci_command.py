import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest
import typer
from typer.testing import CliRunner

from deepeval.cli import link_ci
from deepeval.cli.auth.flow import AuthFlowError
from deepeval.cli.link_ci import command as link_ci_command_module
from deepeval.cli.link_ci.command import ExistingSecretChoice
from deepeval.cli.link_ci import git as link_ci_git
from deepeval.cli.link_ci.git import parse_github_remote
from deepeval.cli.link_ci.invocation import (
    load_test_run_args,
    save_test_run_args,
)
from deepeval.cli.link_ci.constants import (
    EVAL_GATE_ACTION,
    EVAL_GATE_CHECK_NAME,
    EVAL_GATE_ENTRYPOINT,
    EVAL_GATE_ENTRYPOINT_PATH,
    EVAL_GATE_WORKFLOW_PATH,
    MULTI_TURN_EVAL_GATE_ENTRYPOINT,
    WORKFLOW_PATH,
)
from deepeval.cli.link_ci.workflow import (
    PackageManager,
    WorkflowConfig,
    build_workflow,
    detect_package_manager,
)
from deepeval.cli.main import app
from deepeval.config.settings import Settings
from deepeval.confident.api import Api, Endpoints, HttpMethods
from deepeval.confident.types import ConfidentApiError

GITHUB_URL = "https://github.com/acme/support-bot.git"
REPO_ID = 4242
CI_CD_PAGE = "https://app.confident-ai.com/project/p1/ci-cd/4242"
BRANCH = link_ci_command_module.DEFAULT_BRANCH_NAME

runner = CliRunner()


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture(autouse=True)
def _never_call_the_real_gh(monkeypatch):
    monkeypatch.setattr(link_ci_git, "find_gh", lambda: None)
    monkeypatch.setattr(link_ci_command_module, "find_gh", lambda: None)
    monkeypatch.setattr(
        link_ci_command_module, "find_authenticated_gh", lambda _: None
    )
    for name in (
        *link_ci_git.GH_TOKEN_VARIABLES,
        *link_ci_git.GH_ENTERPRISE_TOKEN_VARIABLES,
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_local_api_keys(monkeypatch):
    for name in Settings.model_fields:
        if name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git_config = tmp_path / "gitconfig"
    git_config.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(git_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-b", "main")
    _git(work, "config", "user.name", "Test")
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "config", "commit.gpgsign", "false")
    _git(work, "remote", "add", "origin", GITHUB_URL)
    _git(work, "config", f"url.{remote}.insteadOf", GITHUB_URL)
    (work / "README.md").write_text("support bot\n")
    _git(work, "add", "README.md")
    _git(work, "commit", "-m", "init")
    _git(work, "push", "-u", "origin", "main")
    monkeypatch.chdir(work)
    return SimpleNamespace(work=work, remote=remote)


def _remote_file(repo, ref: str, path: str) -> Optional[str]:
    result = subprocess.run(
        ["git", "--git-dir", str(repo.remote), "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
    )
    return result.stdout if result.returncode == 0 else None


def _write_test_file(repo) -> None:
    (repo.work / "tests").mkdir()
    (repo.work / "tests" / "test_example.py").write_text("def test_x(): pass\n")


PULL_REQUEST_URL = "https://github.com/acme/support-bot/pull/1"


class FakeGh:
    def __init__(self):
        self.calls: List[SimpleNamespace] = []
        self.repository_secrets: List[str] = []
        self.organization_secrets: List[str] = []
        self.secrets_listable = True
        self.open_pull_requests: Dict[str, str] = {}

    def __call__(self, gh, args, input=None):
        self.calls.append(SimpleNamespace(args=args, input=input))
        returncode = 0
        if args[:2] == ["pr", "create"]:
            stdout = f"{PULL_REQUEST_URL}\n"
        elif args[:2] == ["pr", "list"]:
            head = args[args.index("--head") + 1]
            stdout = self.open_pull_requests.get(head, "")
        elif args[0] == "api" and args[1].endswith("/actions/secrets"):
            stdout = "\n".join(self.repository_secrets)
            returncode = 0 if self.secrets_listable else 1
        elif args[0] == "api" and args[1].endswith(
            "/actions/organization-secrets"
        ):
            stdout = "\n".join(self.organization_secrets)
        elif args[0] == "api":
            stdout = f"{REPO_ID}\n"
        else:
            stdout = ""
        return subprocess.CompletedProcess(
            args, returncode, stdout=stdout, stderr=""
        )

    def secrets_set(self) -> Dict[str, str]:
        return {
            call.args[2]: call.input
            for call in self.calls
            if call.args[:2] == ["secret", "set"]
        }

    def writes(self) -> List[List[str]]:
        return [
            call.args[:2]
            for call in self.calls
            if call.args[:2] in (["secret", "set"], ["pr", "create"])
        ]


def test_pushes_a_branch_with_the_workflow_and_the_uncommitted_test_file_and_leaves_the_working_tree_alone(
    repo,
):
    _write_test_file(repo)
    save_test_run_args(["tests/test_example.py", "-n", "2"])
    status_before = _git(repo.work, "status", "--porcelain")

    result = runner.invoke(app, ["link-ci", "--yes"])

    assert result.exit_code == 0, result.output
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "deepeval test run tests/test_example.py -n 2" in workflow
    assert 'branches: ["main"]' in workflow
    assert "CONFIDENT_API_KEY: ${{ secrets.CONFIDENT_API_KEY }}" in workflow
    assert "OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}" in workflow
    assert _remote_file(repo, BRANCH, "tests/test_example.py") is not None
    assert _remote_file(repo, "main", WORKFLOW_PATH) is None

    assert _git(repo.work, "branch", "--show-current") == "main"
    assert _git(repo.work, "status", "--porcelain") == status_before
    assert _git(repo.work, "branch", "--list", BRANCH) == ""
    assert len(_git(repo.work, "worktree", "list").splitlines()) == 1

    assert (
        f"https://github.com/acme/support-bot/compare/main...{BRANCH}?expand=1"
        in result.output
    )
    assert "Add CONFIDENT_API_KEY, OPENAI_API_KEY as repository secrets" in (
        result.output
    )


def test_with_gh_sets_secrets_from_local_keys_before_opening_the_pull_request(
    repo, monkeypatch
):
    _write_test_file(repo)
    _git(repo.work, "add", "tests")
    _git(repo.work, "commit", "-m", "tests")
    _git(repo.work, "push")
    monkeypatch.setenv("CONFIDENT_API_KEY", "confident-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    fake_gh = FakeGh()
    monkeypatch.setattr(
        link_ci_command_module, "find_authenticated_gh", lambda _: "gh"
    )
    monkeypatch.setattr(link_ci_command_module, "run_gh", fake_gh)

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 0, result.output
    assert [call.args[:2] for call in fake_gh.calls] == [
        ["api", "repos/acme/support-bot/actions/secrets"],
        ["api", "repos/acme/support-bot/actions/organization-secrets"],
        ["secret", "set"],
        ["secret", "set"],
        ["pr", "create"],
    ]
    assert fake_gh.secrets_set() == {
        "ANTHROPIC_API_KEY": "anthropic-key",
        "CONFIDENT_API_KEY": "confident-key",
    }
    assert all(
        "anthropic-key" not in arg for c in fake_gh.calls for arg in c.args
    )
    pr_args = fake_gh.calls[-1].args
    assert pr_args[pr_args.index("--base") + 1] == "main"
    assert pr_args[pr_args.index("--head") + 1] == BRANCH
    assert "Opened pull request #1" in result.output
    assert "https://github.com/acme/support-bot/pull/1" in result.output
    assert "before the first run" not in result.output
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}" in workflow
    assert "OPENAI_API_KEY" not in workflow


def test_exits_early_when_the_workflow_is_already_on_the_default_branch(repo):
    _write_test_file(repo)
    (repo.work / ".github" / "workflows").mkdir(parents=True)
    (repo.work / WORKFLOW_PATH).write_text("name: DeepEval\n")
    _git(repo.work, "add", ".github")
    _git(repo.work, "commit", "-m", "ci")
    _git(repo.work, "push")

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 0, result.output
    assert f"{WORKFLOW_PATH} on main already runs" in result.output
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None


def test_exits_early_when_another_workflow_already_runs_deepeval_tests(repo):
    _write_test_file(repo)
    (repo.work / ".github" / "workflows").mkdir(parents=True)
    (repo.work / ".github" / "workflows" / "ci.yaml").write_text(
        "jobs:\n  test:\n    steps:\n      - run: deepeval test run tests\n"
    )
    _git(repo.work, "add", ".github")
    _git(repo.work, "commit", "-m", "ci")
    _git(repo.work, "push")

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 0, result.output
    assert ".github/workflows/ci.yaml on main already runs" in result.output
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None


def test_refuses_to_reuse_a_branch_that_already_exists_on_origin_and_suggests_a_free_one(
    repo,
):
    _write_test_file(repo)
    _git(repo.work, "push", "origin", f"main:refs/heads/{BRANCH}")
    _git(repo.work, "push", "origin", f"main:refs/heads/{BRANCH}-2")

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 1
    assert f"The branch {BRANCH} already exists on origin" in result.output
    assert f"--branch {BRANCH}-3" in result.output


def test_a_local_branch_with_the_same_name_neither_blocks_the_push_nor_changes(
    repo,
):
    _write_test_file(repo)
    _git(repo.work, "branch", BRANCH)
    local_branch_before = _git(repo.work, "rev-parse", BRANCH)

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 0, result.output
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is not None
    assert _git(repo.work, "rev-parse", BRANCH) == local_branch_before
    assert len(_git(repo.work, "worktree", "list").splitlines()) == 1


def test_cancelling_a_prompt_pushes_nothing(repo, monkeypatch):
    _write_test_file(repo)

    def cancel(message):
        raise typer.Abort()

    monkeypatch.setattr(link_ci_command_module, "prompt_confirm", cancel)

    result = runner.invoke(app, ["link-ci", "tests/test_example.py"])

    assert result.exit_code == 1
    assert "Cancelled. Nothing was pushed." in result.output
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None


def test_fails_outside_a_github_repository(repo):
    _git(repo.work, "remote", "set-url", "origin", "https://gitlab.com/a/b.git")
    _write_test_file(repo)

    result = runner.invoke(app, ["link-ci", "tests/test_example.py"])

    assert result.exit_code == 1
    assert "isn't on GitHub" in result.output


def test_fails_when_no_test_run_was_recorded_and_no_path_is_given(repo):
    result = runner.invoke(app, ["link-ci"])

    assert result.exit_code == 1
    assert "Run `deepeval test run <path>` first" in result.output


@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "git@github.com:acme/support-bot.git",
            ("github.com", "acme", "support-bot"),
        ),
        (
            "https://github.com/acme/support-bot",
            ("github.com", "acme", "support-bot"),
        ),
        (
            "https://token@github.com/acme/support-bot.git",
            ("github.com", "acme", "support-bot"),
        ),
        (
            "ssh://git@github.example.com:22/acme/support-bot.git",
            ("github.example.com", "acme", "support-bot"),
        ),
        ("https://gitlab.com/acme/support-bot.git", None),
        ("https://github.com/acme", None),
    ],
)
def test_parse_github_remote(url, expected):
    repository = parse_github_remote(url)
    assert (
        (repository.host, repository.owner, repository.name)
        if repository
        else None
    ) == expected


def _config(**overrides) -> WorkflowConfig:
    values = dict(
        default_branch="main",
        python_version="3.12",
        package_manager=PackageManager.PIP,
        test_run_args=["tests/test_example.py"],
        secret_sources={
            "CONFIDENT_API_KEY": "CONFIDENT_API_KEY",
            "OPENAI_API_KEY": "OPENAI_API_KEY",
        },
    )
    values.update(overrides)
    return WorkflowConfig(**values)


def test_workflow_is_valid_yaml_with_quoted_values():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(
        build_workflow(
            _config(
                working_directory="services/bot",
                env={"CONFIDENT_BASE_URL": "https://confident.internal:8443"},
                test_run_args=[
                    "tests/test_a.py::test_x",
                    "-m",
                    "not slow: yet",
                ],
            )
        )
    )

    job = workflow["jobs"]["deepeval"]
    assert workflow[True]["push"]["branches"] == ["main"]
    assert job["defaults"]["run"]["working-directory"] == "services/bot"
    assert job["env"]["CONFIDENT_BASE_URL"] == "https://confident.internal:8443"
    assert job["steps"][-1]["run"].strip() == (
        "deepeval test run tests/test_a.py::test_x -m 'not slow: yet'"
    )


@pytest.mark.parametrize(
    "lockfile, install, run_prefix",
    [
        ("uv.lock", "uv sync", "uv run deepeval"),
        ("poetry.lock", "poetry install", "poetry run deepeval"),
        (
            "requirements.txt",
            "pip install -r requirements.txt deepeval",
            "deepeval",
        ),
        (None, "pip install deepeval", "deepeval"),
    ],
)
def test_install_step_follows_the_lockfile(
    tmp_path, lockfile, install, run_prefix
):
    if lockfile:
        (tmp_path / lockfile).write_text("")
    workflow = build_workflow(
        _config(package_manager=detect_package_manager(tmp_path))
    )

    assert install in workflow
    assert f"{run_prefix} test run tests/test_example.py" in workflow


def test_requirements_that_list_deepeval_are_not_extended():
    workflow = build_workflow(
        _config(
            package_manager=PackageManager.PIP_REQUIREMENTS,
            requirements_mention_deepeval=True,
        )
    )

    assert "run: pip install -r requirements.txt\n" in workflow


def test_saved_test_run_args_round_trip():
    assert load_test_run_args() is None
    save_test_run_args(["tests", "-m", "smoke"])
    assert load_test_run_args() == ["tests", "-m", "smoke"]


@pytest.fixture
def interactive_terminal(monkeypatch):
    monkeypatch.setattr(
        link_ci_command_module, "_is_interactive_terminal", lambda: True
    )
    monkeypatch.setattr(link_ci_command_module, "is_in_ci_env", lambda: False)


def test_hint_is_silent_when_output_is_not_a_terminal(
    repo, capsys, monkeypatch
):
    monkeypatch.setattr(link_ci_command_module, "is_in_ci_env", lambda: False)

    link_ci.print_link_ci_hint()

    assert capsys.readouterr().out == ""


def test_hint_shows_in_a_github_repository_without_the_workflow(
    repo, interactive_terminal, capsys
):
    link_ci.print_link_ci_hint()

    assert "Run deepeval link-ci" in capsys.readouterr().out


def test_hint_is_silent_once_the_workflow_exists(
    repo, interactive_terminal, capsys
):
    (repo.work / ".github" / "workflows").mkdir(parents=True)
    (repo.work / WORKFLOW_PATH).write_text("name: DeepEval\n")

    link_ci.print_link_ci_hint()

    assert capsys.readouterr().out == ""


def test_hint_is_silent_when_another_workflow_runs_deepeval_tests(
    repo, interactive_terminal, capsys
):
    (repo.work / ".github" / "workflows").mkdir(parents=True)
    (repo.work / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n  test:\n    steps:\n      - run: deepeval test run tests\n"
    )

    link_ci.print_link_ci_hint()

    assert capsys.readouterr().out == ""


def test_hint_is_silent_in_ci(repo, interactive_terminal, capsys, monkeypatch):
    monkeypatch.setattr(link_ci_command_module, "is_in_ci_env", lambda: True)

    link_ci.print_link_ci_hint()

    assert capsys.readouterr().out == ""


class _Recorder:
    def __init__(self, result=None):
        self.calls = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        return self.result


@pytest.fixture
def test_run_command(monkeypatch, tmp_path):
    from deepeval.cli.test import command as test_command_module

    (tmp_path / "test_example.py").write_text("def test_x(): pass\n")
    recorders = SimpleNamespace(
        link=_Recorder(),
        hint=_Recorder(),
        wrap_up=_Recorder(("https://app.confident-ai.com/run", "test-run-1")),
    )
    monkeypatch.setattr(test_command_module.pytest, "main", lambda args: 1)
    monkeypatch.setattr(
        test_command_module.global_test_run_manager,
        "wrap_up_test_run",
        recorders.wrap_up,
    )
    monkeypatch.setattr(
        test_command_module,
        "link_test_run_to_github_repository",
        recorders.link,
    )
    monkeypatch.setattr(
        test_command_module, "print_link_ci_hint", recorders.hint
    )
    return SimpleNamespace(module=test_command_module, **vars(recorders))


def test_test_run_links_the_uploaded_run_with_the_pytest_exit_code_and_remembers_its_args(
    test_run_command, monkeypatch
):
    monkeypatch.setattr(test_run_command.module, "is_in_ci_env", lambda: False)

    result = runner.invoke(
        app,
        [
            "test",
            "run",
            "test_example.py",
            "--identifier",
            "nightly",
            "-m",
            "smoke",
        ],
    )

    assert result.exit_code == 1, result.output
    assert test_run_command.link.calls == [("test-run-1", 1)]
    assert load_test_run_args() == [
        "test_example.py",
        "--identifier",
        "nightly",
        "-m",
        "smoke",
    ]
    assert len(test_run_command.hint.calls) == 1


def test_test_run_in_ci_neither_remembers_its_args_nor_prints_the_hint(
    test_run_command, monkeypatch
):
    monkeypatch.setattr(test_run_command.module, "is_in_ci_env", lambda: True)

    runner.invoke(app, ["test", "run", "test_example.py"])

    assert test_run_command.link.calls == [("test-run-1", 1)]
    assert load_test_run_args() is None
    assert test_run_command.hint.calls == []


def test_test_run_without_an_upload_does_not_link(
    test_run_command, monkeypatch
):
    test_run_command.wrap_up.result = None
    monkeypatch.setattr(test_run_command.module, "is_in_ci_env", lambda: True)

    runner.invoke(app, ["test", "run", "test_example.py"])

    assert test_run_command.link.calls == []


class FakeRegistration:
    def __init__(self, repo, error: Optional[Exception] = None):
        self.repo = repo
        self.error = error
        self.source: Optional[str] = None
        self.multi_turn: Optional[bool] = None
        self.check_error: Optional[Exception] = None
        self.checks: List[SimpleNamespace] = []
        self.calls: List[SimpleNamespace] = []

    def __call__(self, method, endpoint, body=None, **kwargs):
        if method is HttpMethods.GET:
            self.checks.append(
                SimpleNamespace(
                    endpoint=endpoint, url_params=kwargs.get("url_params")
                )
            )
            if self.check_error:
                raise self.check_error
            return {"source": self.source}, None
        self.calls.append(
            SimpleNamespace(
                method=method,
                endpoint=endpoint,
                body=body,
                branch_pushed=_remote_file(
                    self.repo, BRANCH, EVAL_GATE_WORKFLOW_PATH
                )
                is not None,
            )
        )
        if self.error:
            raise self.error
        data = {"id": "repository-1"}
        if self.multi_turn is not None:
            data["multiTurn"] = self.multi_turn
        return data, CI_CD_PAGE


@pytest.fixture
def eval_gate(repo, monkeypatch):
    monkeypatch.setenv("CONFIDENT_API_KEY", "confident-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.delenv("CONFIDENT_BASE_URL", raising=False)
    fake_gh = FakeGh()
    registration = FakeRegistration(repo)
    monkeypatch.setattr(
        link_ci_command_module, "find_authenticated_gh", lambda _: "gh"
    )
    monkeypatch.setattr(link_ci_command_module, "run_gh", fake_gh)
    monkeypatch.setattr(Api, "send_request", registration)
    return SimpleNamespace(gh=fake_gh, registration=registration)


EVAL_GATE_ARGS = [
    "link-ci",
    "--dataset",
    "support-goldens",
    "--evaluator-collection",
    "Support quality",
    "--yes",
]


def test_eval_gate_registers_the_repository_then_pushes_the_workflow_and_the_run_stub(
    repo, eval_gate
):
    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    registration = eval_gate.registration.calls[0]
    assert registration.method is HttpMethods.POST
    assert registration.endpoint is Endpoints.EVAL_GATE_REPOSITORIES_ENDPOINT
    assert registration.body == {
        "repoId": REPO_ID,
        "owner": "acme",
        "name": "support-bot",
        "defaultBranch": "main",
        "datasetAlias": "support-goldens",
        "evaluatorCollection": "Support quality",
    }
    assert registration.branch_pushed is False

    workflow = _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH)
    assert f"uses: {EVAL_GATE_ACTION}" in workflow
    assert "dataset_alias" not in workflow
    assert "dataset_version" not in workflow
    assert "confident_api_key: ${{ secrets.CONFIDENT_API_KEY }}" in workflow
    assert "OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}" in workflow
    assert "      CONFIDENT_API_KEY:" not in workflow
    assert (
        _remote_file(repo, BRANCH, EVAL_GATE_ENTRYPOINT_PATH)
        == EVAL_GATE_ENTRYPOINT
    )
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None

    assert [call.args[:2] for call in eval_gate.gh.calls] == [
        ["api", "repos/acme/support-bot"],
        ["api", "repos/acme/support-bot/actions/secrets"],
        ["api", "repos/acme/support-bot/actions/organization-secrets"],
        ["secret", "set"],
        ["secret", "set"],
        ["pr", "create"],
    ]
    pr_args = eval_gate.gh.calls[-1].args
    assert (
        pr_args[pr_args.index("--title") + 1]
        == link_ci_command_module.EVAL_GATE_COMMIT_MESSAGE
    )
    assert "Opened pull request #1" in result.output
    assert CI_CD_PAGE in result.output
    assert "run(input)" in result.output


def test_eval_gate_tells_confident_ai_which_pull_request_adds_the_gate(
    repo, eval_gate
):
    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    connected, recorded = eval_gate.registration.calls
    assert recorded.endpoint is Endpoints.EVAL_GATE_REPOSITORIES_ENDPOINT
    assert recorded.body == {**connected.body, "linkPullRequestNumber": 1}
    assert connected.branch_pushed is False
    assert recorded.branch_pushed is True


def test_eval_gate_still_succeeds_when_confident_ai_cant_record_the_pull_request(
    repo, eval_gate, monkeypatch
):
    bodies = []

    def register(self, method, endpoint, body=None, **kwargs):
        if method is HttpMethods.GET:
            return {"source": None}, None
        bodies.append(body)
        if "linkPullRequestNumber" in body:
            raise ConfidentApiError("Confident AI is unavailable.")
        return {"id": "repository-1"}, CI_CD_PAGE

    monkeypatch.setattr(Api, "send_request", register)

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    assert "Opened pull request #1" in result.output
    assert ["linkPullRequestNumber" in body for body in bodies] == [False, True]


def test_eval_gate_workflow_is_valid_yaml_that_runs_the_action_last(
    repo, eval_gate
):
    yaml = pytest.importorskip("yaml")

    runner.invoke(app, [*EVAL_GATE_ARGS, "--dataset-version", "ci-main"])

    workflow = yaml.safe_load(
        _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH)
    )
    job = workflow["jobs"]["eval-gate"]
    assert workflow[True]["push"]["branches"] == ["main"]
    assert job["steps"][-1]["uses"] == EVAL_GATE_ACTION
    assert "dataset_version" not in job["steps"][-1]["with"]
    assert job["steps"][-1]["with"]["base_url"].startswith("https://")
    assert eval_gate.registration.calls[0].body["datasetVersion"] == "ci-main"


def test_eval_gate_pushes_nothing_when_confident_ai_rejects_the_settings(
    repo, eval_gate
):
    eval_gate.registration.error = ConfidentApiError(
        'Dataset "support-goldens" was not found in this project.'
    )

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 1
    assert 'Dataset "support-goldens" was not found in this project.' in (
        result.output
    )
    assert _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH) is None
    assert eval_gate.gh.writes() == []


def test_eval_gate_checks_the_repository_with_confident_ai(repo, eval_gate):
    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    [check] = eval_gate.registration.checks
    assert check.endpoint is Endpoints.EVAL_GATE_REPOSITORY_ENDPOINT
    assert check.url_params == {"repoId": REPO_ID}


def test_eval_gate_stops_before_the_plan_when_this_projects_github_app_manages_the_repository(
    repo, eval_gate
):
    eval_gate.registration.source = "INTEGRATION"

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 1
    assert "connected to this project through the" in result.output
    assert "Setting up Confident AI's eval gate" not in result.output
    assert eval_gate.registration.calls == []
    assert eval_gate.gh.writes() == []


def test_eval_gate_stops_before_the_plan_when_another_projects_github_app_owns_the_repository(
    repo, eval_gate
):
    eval_gate.registration.check_error = ConfidentApiError(
        "This repository is connected to another Confident AI project through "
        "the GitHub App."
    )

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 1
    assert "connected to another Confident AI project" in result.output
    assert "Setting up Confident AI's eval gate" not in result.output
    assert eval_gate.registration.calls == []
    assert eval_gate.gh.writes() == []


def test_eval_gate_connects_nothing_when_its_branch_is_taken(repo, eval_gate):
    _git(repo.work, "push", "origin", f"main:refs/heads/{BRANCH}")
    eval_gate.gh.open_pull_requests[BRANCH] = PULL_REQUEST_URL

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 1
    assert f"with the open pull request {PULL_REQUEST_URL}" in result.output
    assert eval_gate.registration.calls == []
    assert eval_gate.gh.writes() == []


def test_eval_gate_connects_nothing_when_the_secret_choice_is_cancelled(
    repo, eval_gate, prompts, monkeypatch
):
    eval_gate.gh.repository_secrets = ["CONFIDENT_API_KEY"]

    def cancel(message, choices):
        raise AuthFlowError("Selection cancelled.")

    monkeypatch.setattr(link_ci_command_module, "prompt_select", cancel)

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 1
    assert "Cancelled. Nothing was pushed." in result.output
    assert eval_gate.registration.calls == []
    assert eval_gate.gh.writes() == []


def test_eval_gate_passes_a_renamed_api_key_secret_to_the_action(
    repo, eval_gate
):
    eval_gate.gh.repository_secrets = ["CONFIDENT_API_KEY"]

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    assert eval_gate.gh.secrets_set() == {
        "DEEPEVAL_CONFIDENT_API_KEY": "confident-key",
        "OPENAI_API_KEY": "openai-key",
    }
    workflow = _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH)
    assert (
        "confident_api_key: ${{ secrets.DEEPEVAL_CONFIDENT_API_KEY }}"
        in workflow
    )
    assert "      CONFIDENT_API_KEY:" not in workflow


def test_eval_gate_pushes_a_local_confident_eval_as_it_is(repo, eval_gate):
    (repo.work / EVAL_GATE_ENTRYPOINT_PATH).write_text(
        "def run(input):\n    return input\n"
    )

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    assert _remote_file(repo, BRANCH, EVAL_GATE_ENTRYPOINT_PATH) == (
        "def run(input):\n    return input\n"
    )
    assert "Implement" not in result.output


def test_eval_gate_for_a_multi_turn_dataset_pushes_a_stub_that_follows_the_conversation(
    repo, eval_gate
):
    eval_gate.registration.multi_turn = True

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    stub = _remote_file(repo, BRANCH, EVAL_GATE_ENTRYPOINT_PATH)
    assert stub == MULTI_TURN_EVAL_GATE_ENTRYPOINT
    assert "def run(input, turns=None, thread_id=None):" in stub
    compile(stub, EVAL_GATE_ENTRYPOINT_PATH, "exec")
    pr_args = eval_gate.gh.calls[-1].args
    body = pr_args[pr_args.index("--body") + 1]
    assert "run(input, turns, thread_id)" in body
    assert "run(input)" not in body
    assert "Implement run(input, turns, thread_id)" in result.output


def test_eval_gate_for_a_single_turn_dataset_keeps_the_single_input_stub(
    repo, eval_gate
):
    eval_gate.registration.multi_turn = False

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    assert (
        _remote_file(repo, BRANCH, EVAL_GATE_ENTRYPOINT_PATH)
        == EVAL_GATE_ENTRYPOINT
    )
    assert "turns" not in result.output


def test_eval_gate_points_out_the_signature_when_a_multi_turn_repository_has_its_own_run(
    repo, eval_gate
):
    eval_gate.registration.multi_turn = True
    (repo.work / EVAL_GATE_ENTRYPOINT_PATH).write_text(
        "def run(input):\n    return input\n"
    )

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    assert _remote_file(repo, BRANCH, EVAL_GATE_ENTRYPOINT_PATH) == (
        "def run(input):\n    return input\n"
    )
    assert "needs run(input, turns, thread_id)" in result.output


def test_eval_gate_pushes_nothing_when_the_new_dataset_needs_other_evaluators(
    repo, eval_gate
):
    message = (
        'Dataset "chats" is multi-turn, but evaluator collection "Quality" is '
        "single-turn. Pass a multi-turn evaluator collection with "
        "--evaluator-collection."
    )
    eval_gate.registration.error = ConfidentApiError(message)

    result = runner.invoke(app, ["link-ci", "--dataset", "chats", "--yes"])

    assert result.exit_code == 1
    assert message in result.output
    assert _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH) is None


def test_eval_gate_already_on_the_default_branch_only_updates_the_settings(
    repo, eval_gate
):
    workflow = repo.work / EVAL_GATE_WORKFLOW_PATH
    workflow.parent.mkdir(parents=True)
    workflow.write_text(f"name: {EVAL_GATE_CHECK_NAME}\n")
    _git(repo.work, "add", ".github")
    _git(repo.work, "commit", "-m", "gate")
    _git(repo.work, "push")

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    assert len(eval_gate.registration.calls) == 1
    assert "already runs Confident AI's eval gate" in result.output
    assert CI_CD_PAGE in result.output
    assert _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH) is None


def test_eval_gate_refuses_a_localhost_api_ci_cant_reach(
    repo, eval_gate, monkeypatch
):
    monkeypatch.setenv("CONFIDENT_BASE_URL", "http://localhost:4000")

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 1
    assert "GitHub Actions can't reach" in result.output
    assert eval_gate.registration.calls == []


def test_eval_gate_needs_a_confident_api_key(repo, eval_gate, monkeypatch):
    monkeypatch.delenv("CONFIDENT_API_KEY")

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 1
    assert "deepeval login" in result.output
    assert eval_gate.registration.calls == []


def test_eval_gate_without_gh_explains_how_to_install_it(
    repo, eval_gate, monkeypatch
):
    monkeypatch.setattr(
        link_ci_command_module, "find_authenticated_gh", lambda _: None
    )

    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 1
    assert "https://cli.github.com" in result.output
    assert eval_gate.registration.calls == []


@pytest.fixture
def gh_logged_out(eval_gate, monkeypatch):
    logins = []
    monkeypatch.setattr(
        link_ci_command_module, "find_authenticated_gh", lambda _: None
    )
    monkeypatch.setattr(link_ci_command_module, "find_gh", lambda: "gh")
    monkeypatch.setattr(
        link_ci_command_module, "_is_interactive_terminal", lambda: True
    )
    monkeypatch.setattr(
        link_ci_command_module,
        "login_gh",
        lambda gh, host: logins.append(host),
    )
    return logins


def test_eval_gate_errors_when_the_gh_login_is_declined(
    repo, eval_gate, gh_logged_out, monkeypatch
):
    monkeypatch.setattr(
        link_ci_command_module, "prompt_confirm", lambda message: False
    )

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 1
    assert "gh auth login --hostname github.com" in result.output
    assert gh_logged_out == []
    assert eval_gate.registration.calls == []


def test_eval_gate_logs_in_to_gh_when_asked_and_carries_on(
    repo, eval_gate, gh_logged_out, monkeypatch
):
    monkeypatch.setattr(
        link_ci_command_module, "prompt_confirm", lambda message: True
    )
    monkeypatch.setattr(
        link_ci_command_module,
        "find_authenticated_gh",
        lambda _: "gh" if gh_logged_out else None,
    )

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 0, result.output
    assert gh_logged_out == ["github.com"]
    assert [
        call.body.get("linkPullRequestNumber")
        for call in eval_gate.registration.calls
    ] == [None, 1]


@pytest.mark.parametrize(
    "args, message",
    [
        (
            ["link-ci", "--dataset-version", "ci-main"],
            "Pass --dataset too",
        ),
        (
            ["link-ci", "tests/test_example.py", "--dataset", "goldens"],
            "not both",
        ),
    ],
)
def test_eval_gate_rejects_conflicting_options(repo, eval_gate, args, message):
    result = runner.invoke(app, args)

    assert result.exit_code == 1
    assert message in result.output
    assert eval_gate.registration.calls == []


def test_unit_tests_without_gh_point_to_installing_it(repo):
    _write_test_file(repo)

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 0, result.output
    assert "Install the GitHub CLI (https://cli.github.com)" in result.output


def test_unit_tests_never_send_ci_to_a_localhost_backend(repo, monkeypatch):
    _write_test_file(repo)
    monkeypatch.setenv("CONFIDENT_BASE_URL", "http://127.0.0.1:4000")

    result = runner.invoke(app, ["link-ci", "tests/test_example.py", "--yes"])

    assert result.exit_code == 0, result.output
    assert "CONFIDENT_BASE_URL" not in _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "GitHub Actions can't reach" in result.output


UNIT_TEST_ARGS = ["link-ci", "tests/test_example.py"]


@pytest.fixture
def unit_tests_with_gh(repo, monkeypatch):
    _write_test_file(repo)
    _git(repo.work, "add", "tests")
    _git(repo.work, "commit", "-m", "tests")
    _git(repo.work, "push")
    monkeypatch.setenv("CONFIDENT_API_KEY", "confident-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    fake_gh = FakeGh()
    monkeypatch.setattr(
        link_ci_command_module, "find_authenticated_gh", lambda _: "gh"
    )
    monkeypatch.setattr(link_ci_command_module, "run_gh", fake_gh)
    return fake_gh


def _push_workflow_reading_the_confident_api_key(repo) -> None:
    workflow = repo.work / ".github" / "workflows" / "test_confident.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(
        "jobs:\n  test:\n    env:\n"
        "      CONFIDENT_API_KEY: ${{ secrets.CONFIDENT_API_KEY }}\n"
    )
    _git(repo.work, "add", ".github")
    _git(repo.work, "commit", "-m", "ci")
    _git(repo.work, "push")


@pytest.fixture
def prompts(monkeypatch):
    recorded = SimpleNamespace(selects=[], choice=None, names=[])

    def select(message, choices):
        recorded.selects.append(
            SimpleNamespace(message=message, choices=choices)
        )
        return recorded.choice

    def text(message, default=None):
        return recorded.names.pop(0) if recorded.names else default

    monkeypatch.setattr(link_ci_command_module, "prompt_select", select)
    monkeypatch.setattr(link_ci_command_module, "prompt_text", text)
    monkeypatch.setattr(
        link_ci_command_module, "prompt_confirm", lambda message: True
    )
    return recorded


def test_refuses_a_branch_with_an_open_pull_request_and_names_it(
    repo, unit_tests_with_gh
):
    _git(repo.work, "push", "origin", f"main:refs/heads/{BRANCH}")
    unit_tests_with_gh.open_pull_requests[BRANCH] = PULL_REQUEST_URL

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 1
    assert f"with the open pull request {PULL_REQUEST_URL}" in result.output
    assert f"--branch {BRANCH}-2" in result.output
    assert unit_tests_with_gh.writes() == []


@pytest.mark.parametrize(
    "choice, api_key_secret, secrets_set",
    [
        (
            ExistingSecretChoice.RENAME,
            "DEEPEVAL_CONFIDENT_API_KEY",
            {
                "DEEPEVAL_CONFIDENT_API_KEY": "confident-key",
                "OPENAI_API_KEY": "openai-key",
            },
        ),
        (
            ExistingSecretChoice.KEEP,
            "CONFIDENT_API_KEY",
            {"OPENAI_API_KEY": "openai-key"},
        ),
        (
            ExistingSecretChoice.OVERWRITE,
            "CONFIDENT_API_KEY",
            {
                "CONFIDENT_API_KEY": "confident-key",
                "OPENAI_API_KEY": "openai-key",
            },
        ),
    ],
)
def test_asks_what_to_do_with_a_secret_the_repository_already_has(
    repo, unit_tests_with_gh, prompts, choice, api_key_secret, secrets_set
):
    _push_workflow_reading_the_confident_api_key(repo)
    unit_tests_with_gh.repository_secrets = ["CONFIDENT_API_KEY"]
    prompts.choice = choice

    result = runner.invoke(app, UNIT_TEST_ARGS)

    assert result.exit_code == 0, result.output
    [select] = prompts.selects
    assert select.message.startswith(
        "CONFIDENT_API_KEY is already a secret of acme/support-bot, used by "
        ".github/workflows/test_confident.yml."
    )
    assert select.choices[0][1] is ExistingSecretChoice.RENAME
    assert any(
        "only if it's this project's API key" in label
        for label, _ in select.choices
    )
    assert unit_tests_with_gh.secrets_set() == secrets_set
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert f"CONFIDENT_API_KEY: ${{{{ secrets.{api_key_secret} }}}}" in workflow
    assert "before the first run" not in result.output


def test_with_yes_never_overwrites_a_secret_and_picks_a_free_name(
    repo, unit_tests_with_gh, monkeypatch
):
    unit_tests_with_gh.repository_secrets = [
        "CONFIDENT_API_KEY",
        "DEEPEVAL_CONFIDENT_API_KEY",
    ]

    def never_ask(message, choices):
        raise AssertionError("--yes must not prompt")

    monkeypatch.setattr(link_ci_command_module, "prompt_select", never_ask)

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    assert unit_tests_with_gh.secrets_set() == {
        "DEEPEVAL_CONFIDENT_API_KEY_2": "confident-key",
        "OPENAI_API_KEY": "openai-key",
    }
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert (
        "CONFIDENT_API_KEY: ${{ secrets.DEEPEVAL_CONFIDENT_API_KEY_2 }}"
        in workflow
    )
    assert "goes in a new secret, DEEPEVAL_CONFIDENT_API_KEY_2" in result.output


def test_reads_a_renamed_secret_when_an_organization_secret_has_the_name(
    repo, unit_tests_with_gh
):
    unit_tests_with_gh.organization_secrets = ["OPENAI_API_KEY"]

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    assert unit_tests_with_gh.secrets_set() == {
        "CONFIDENT_API_KEY": "confident-key",
        "DEEPEVAL_OPENAI_API_KEY": "openai-key",
    }
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "OPENAI_API_KEY: ${{ secrets.DEEPEVAL_OPENAI_API_KEY }}" in workflow
    assert "CONFIDENT_API_KEY: ${{ secrets.CONFIDENT_API_KEY }}" in workflow
    assert "an organization secret available to acme/support-bot" in (
        result.output
    )


def test_asks_again_for_a_secret_name_github_would_reject(
    repo, unit_tests_with_gh, prompts
):
    unit_tests_with_gh.repository_secrets = ["CONFIDENT_API_KEY"]
    prompts.choice = ExistingSecretChoice.RENAME
    prompts.names = ["1KEY", "github_key", "openai_api_key", "gate_key"]

    result = runner.invoke(app, UNIT_TEST_ARGS)

    assert result.exit_code == 0, result.output
    assert "can't start with a number" in result.output
    assert "can't start with GITHUB_" in result.output
    assert "OPENAI_API_KEY is already in use" in result.output
    assert unit_tests_with_gh.secrets_set()["GATE_KEY"] == "confident-key"
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "CONFIDENT_API_KEY: ${{ secrets.GATE_KEY }}" in workflow


def test_a_secret_the_repository_already_has_is_not_reported_missing(
    repo, unit_tests_with_gh, monkeypatch
):
    monkeypatch.delenv("OPENAI_API_KEY")
    unit_tests_with_gh.repository_secrets = ["OPENAI_API_KEY"]

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    assert unit_tests_with_gh.secrets_set() == {
        "CONFIDENT_API_KEY": "confident-key"
    }
    assert "before the first run" not in result.output
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}" in workflow


def test_secrets_are_left_alone_when_the_repository_secrets_cant_be_listed(
    repo, unit_tests_with_gh
):
    unit_tests_with_gh.secrets_listable = False

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    assert unit_tests_with_gh.secrets_set() == {}
    assert "Couldn't check which secrets acme/support-bot already has" in (
        result.output
    )
    assert "Add CONFIDENT_API_KEY, OPENAI_API_KEY as repository secrets" in (
        result.output
    )


def test_cancelling_the_secret_choice_sets_and_pushes_nothing(
    repo, unit_tests_with_gh, prompts, monkeypatch
):
    unit_tests_with_gh.repository_secrets = ["CONFIDENT_API_KEY"]

    def cancel(message, choices):
        raise AuthFlowError("Selection cancelled.")

    monkeypatch.setattr(link_ci_command_module, "prompt_select", cancel)

    result = runner.invoke(app, UNIT_TEST_ARGS)

    assert result.exit_code == 1
    assert "Cancelled. Nothing was pushed." in result.output
    assert unit_tests_with_gh.writes() == []
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None


@pytest.mark.parametrize(
    "content, used",
    [
        ("key: ${{ secrets.CONFIDENT_API_KEY }}", True),
        ("key: ${{ secrets['CONFIDENT_API_KEY'] }}", True),
        ("key: ${{ Secrets.confident_api_key }}", True),
        ("key: ${{ secrets.CONFIDENT_API_KEY_OLD }}", False),
    ],
)
def test_a_workflow_uses_a_secret_only_when_it_names_the_whole_secret(
    content, used
):
    workflows = {".github/workflows/ci.yml": content}

    assert (
        bool(
            link_ci_command_module._workflows_using_secret(
                workflows, "CONFIDENT_API_KEY"
            )
        )
        is used
    )


def test_stops_before_any_prompt_when_gh_cant_sign_in_with_the_token_it_uses(
    repo, monkeypatch
):
    _write_test_file(repo)
    monkeypatch.setenv("GITHUB_TOKEN", "stale-token")
    monkeypatch.setattr(link_ci_command_module, "find_gh", lambda: "gh")

    def never_ask(message):
        raise AssertionError("link-ci must stop before asking anything")

    monkeypatch.setattr(link_ci_command_module, "prompt_confirm", never_ask)

    result = runner.invoke(app, UNIT_TEST_ARGS)

    assert result.exit_code == 1
    assert (
        "gh couldn't sign in to github.com with the GITHUB_TOKEN in your "
        "environment" in " ".join(result.output.split())
    )
    assert "stale-token" not in result.output
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None


def test_a_logged_out_gh_without_a_token_still_pushes_and_prints_the_compare_link(
    repo, monkeypatch
):
    _write_test_file(repo)
    monkeypatch.setattr(link_ci_command_module, "find_gh", lambda: "gh")

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is not None
    assert f"compare/main...{BRANCH}?expand=1" in result.output


@pytest.mark.parametrize(
    "host, env, expected",
    [
        ("github.com", {"GITHUB_TOKEN": "t"}, "GITHUB_TOKEN"),
        ("github.com", {"GH_TOKEN": "t", "GITHUB_TOKEN": "t"}, "GH_TOKEN"),
        ("acme.ghe.com", {"GITHUB_TOKEN": "t"}, "GITHUB_TOKEN"),
        ("github.acme.com", {"GITHUB_TOKEN": "t"}, None),
        (
            "github.acme.com",
            {"GITHUB_ENTERPRISE_TOKEN": "t"},
            "GITHUB_ENTERPRISE_TOKEN",
        ),
        ("github.com", {}, None),
    ],
)
def test_names_the_token_variable_gh_uses_for_the_host(
    monkeypatch, host, env, expected
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert link_ci_git.find_gh_token_variable(host) == expected


def test_asks_which_local_keys_the_tests_use_and_leaves_the_rest_out_of_the_workflow(
    repo, unit_tests_with_gh, prompts, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "elevenlabs-key")
    offered = []

    def checkbox(message, choices, min_selections=1):
        offered.extend(value for _, value in choices)
        return ["OPENAI_API_KEY"]

    monkeypatch.setattr(link_ci_command_module, "prompt_checkbox", checkbox)

    result = runner.invoke(app, UNIT_TEST_ARGS)

    assert result.exit_code == 0, result.output
    assert offered == [
        "ANTHROPIC_API_KEY",
        "ELEVENLABS_API_KEY",
        "OPENAI_API_KEY",
    ]
    assert unit_tests_with_gh.secrets_set() == {
        "CONFIDENT_API_KEY": "confident-key",
        "OPENAI_API_KEY": "openai-key",
    }
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert "CONFIDENT_API_KEY: ${{ secrets.CONFIDENT_API_KEY }}" in workflow
    assert "OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}" in workflow
    assert "ANTHROPIC_API_KEY" not in workflow
    assert "ELEVENLABS_API_KEY" not in workflow
    assert "before the first run" not in result.output


def test_with_yes_copies_every_local_key_without_asking_which(
    repo, unit_tests_with_gh, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    def never_ask(message, choices, min_selections=1):
        raise AssertionError("--yes must not prompt")

    monkeypatch.setattr(link_ci_command_module, "prompt_checkbox", never_ask)

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    assert unit_tests_with_gh.secrets_set() == {
        "ANTHROPIC_API_KEY": "anthropic-key",
        "CONFIDENT_API_KEY": "confident-key",
        "OPENAI_API_KEY": "openai-key",
    }


def test_the_plan_says_where_ci_uploads_its_runs(repo, monkeypatch):
    _write_test_file(repo)
    monkeypatch.setenv("CONFIDENT_BASE_URL", "https://confident.internal:8443")

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    [plan_line] = [
        line for line in result.output.splitlines() if "Uploads to" in line
    ]
    assert "https://confident.internal:8443" in plan_line


def test_follows_the_remotes_default_branch_over_a_stale_origin_head(repo):
    _write_test_file(repo)
    _git(repo.work, "remote", "set-head", "origin", "main")
    _git(repo.work, "push", "origin", "main:refs/heads/develop")
    _git(
        repo.work,
        "--git-dir",
        str(repo.remote),
        "symbolic-ref",
        "HEAD",
        "refs/heads/develop",
    )

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    workflow = _remote_file(repo, BRANCH, WORKFLOW_PATH)
    assert 'branches: ["develop"]' in workflow
    assert f"compare/develop...{BRANCH}?expand=1" in result.output


def test_falls_back_to_the_clones_origin_head_when_the_remote_cant_be_asked(
    repo, tmp_path
):
    _git(repo.work, "remote", "set-head", "origin", "main")
    _git(
        repo.work, "remote", "set-url", "origin", str(tmp_path / "missing.git")
    )

    assert link_ci_git.find_default_branch(repo.work) == "main"


def test_eval_gate_names_a_token_gh_cant_sign_in_with_instead_of_offering_a_login(
    repo, eval_gate, gh_logged_out, monkeypatch
):
    monkeypatch.setenv("GITHUB_TOKEN", "stale-token")

    def never_ask(message):
        raise AssertionError("link-ci must not offer a login gh would refuse")

    monkeypatch.setattr(link_ci_command_module, "prompt_confirm", never_ask)

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 1
    assert "with the GITHUB_TOKEN in your environment" in " ".join(
        result.output.split()
    )
    assert gh_logged_out == []
    assert eval_gate.registration.calls == []


def test_unit_tests_name_a_token_gh_cant_sign_in_with_instead_of_offering_a_login(
    repo, interactive_terminal, monkeypatch
):
    _write_test_file(repo)
    monkeypatch.setenv("GH_TOKEN", "stale-token")
    monkeypatch.setattr(link_ci_command_module, "find_gh", lambda: "gh")
    logins = []
    monkeypatch.setattr(
        link_ci_command_module, "login_gh", lambda gh, host: logins.append(host)
    )

    def never_ask(message):
        raise AssertionError("link-ci must not offer a login gh would refuse")

    monkeypatch.setattr(link_ci_command_module, "prompt_confirm", never_ask)

    result = runner.invoke(app, UNIT_TEST_ARGS)

    assert result.exit_code == 1
    assert "with the GH_TOKEN in your environment" in " ".join(
        result.output.split()
    )
    assert logins == []
    assert _remote_file(repo, BRANCH, WORKFLOW_PATH) is None


def test_the_plan_says_ci_uploads_to_the_hosted_backend_when_the_base_url_is_local(
    repo, monkeypatch
):
    _write_test_file(repo)
    monkeypatch.setenv("CONFIDENT_BASE_URL", "http://localhost:3001")

    result = runner.invoke(app, [*UNIT_TEST_ARGS, "--yes"])

    assert result.exit_code == 0, result.output
    [plan_line] = [
        line for line in result.output.splitlines() if "Uploads to" in line
    ]
    assert "Confident AI's hosted backend" in plan_line
    assert "localhost" not in plan_line


def test_the_eval_gate_plan_says_where_the_runner_uploads(repo, eval_gate):
    result = runner.invoke(app, EVAL_GATE_ARGS)

    assert result.exit_code == 0, result.output
    [plan_line] = [
        line for line in result.output.splitlines() if "Uploads to" in line
    ]
    assert link_ci_command_module.get_base_api_url() in plan_line


def test_eval_gate_asks_which_local_keys_ci_needs(repo, eval_gate, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setattr(
        link_ci_command_module, "prompt_confirm", lambda message: True
    )
    offered = []

    def checkbox(message, choices, min_selections=1):
        offered.extend(value for _, value in choices)
        return ["OPENAI_API_KEY"]

    monkeypatch.setattr(link_ci_command_module, "prompt_checkbox", checkbox)

    result = runner.invoke(app, EVAL_GATE_ARGS[:-1])

    assert result.exit_code == 0, result.output
    assert offered == ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]
    assert eval_gate.gh.secrets_set() == {
        "CONFIDENT_API_KEY": "confident-key",
        "OPENAI_API_KEY": "openai-key",
    }
    workflow = _remote_file(repo, BRANCH, EVAL_GATE_WORKFLOW_PATH)
    assert "OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}" in workflow
    assert "ANTHROPIC_API_KEY" not in workflow


def test_reads_workflows_with_emoji_on_the_default_branch(repo):
    _write_test_file(repo)
    workflow = repo.work / ".github" / "workflows" / "lint.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("name: 🐍 Lint\n", encoding="utf-8")
    _git(repo.work, "add", ".github")
    _git(repo.work, "commit", "-m", "lint")
    _git(repo.work, "push")

    result = runner.invoke(app, ["link-ci", "--yes", "tests/test_example.py"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert link_ci_git.read_workflows_on_ref(repo.work, "origin/main") == {
        ".github/workflows/lint.yml": "name: 🐍 Lint"
    }


# Stands in for `gh`, run with Python: sends its input back.
_ECHO = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"


def test_reads_git_and_gh_output_as_utf8_in_an_ascii_locale(repo):
    (repo.work / "lint.yml").write_text("name: 🐍 Lint", encoding="utf-8")
    _git(repo.work, "add", "lint.yml")
    _git(repo.work, "commit", "-m", "lint")
    # Linux and macOS use UTF-8 by default, so only a child Python with another
    # locale shows whether the helpers rely on it.
    script = """
import json, runpy, sys
helpers = runpy.run_path(sys.argv[1])
workflow = helpers["run_git"](["show", "HEAD:lint.yml"], sys.argv[2])
echoed = helpers["run_gh"](sys.executable, ["-c", sys.argv[3]], "cl\\u00e9")
print(json.dumps([workflow, echoed.stdout]))
"""

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            link_ci_git.__file__,
            str(repo.work),
            _ECHO,
        ],
        env={
            **os.environ,
            "LC_ALL": "C",
            "PYTHONCOERCECLOCALE": "0",
            "PYTHONUTF8": "0",
        },
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["name: 🐍 Lint", "clé"]


def test_run_gh_sends_and_reads_utf8_and_replaces_invalid_bytes():
    result = link_ci_git.run_gh(
        sys.executable,
        ["-c", f"{_ECHO}; sys.stdout.buffer.write(b'\\xff')"],
        input="clé 🐍",
    )

    assert result.stdout == "clé 🐍\ufffd"
