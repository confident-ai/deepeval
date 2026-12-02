"""`deepeval link-ci`: open a pull request that runs `deepeval test run` with
GitHub Actions on every pull request, so each run is linked to the repository
on Confident AI's CI/CD page."""

import re
import shlex
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from pathlib import Path
from typing import (
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Sequence,
    Set,
    Union,
)

import typer
from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table

from deepeval.cli.auth.flow import (
    CONFIDENT_PURPLE,
    AuthFlowError,
    prompt_checkbox,
    prompt_confirm,
    prompt_select,
    prompt_text,
)
from deepeval.cli.link_ci.git import (
    GitHubRepository,
    LinkCiError,
    exists_on_ref,
    find_authenticated_gh,
    find_default_branch,
    find_gh,
    find_gh_token_variable,
    find_github_repository,
    find_repository_root,
    find_workflows_on_ref_containing,
    list_remote_branches,
    read_workflows_on_ref,
    remote_branch_exists,
    run_gh,
    run_git,
)
from deepeval.cli.link_ci.invocation import load_test_run_args
from deepeval.cli.link_ci.workflow import (
    WORKFLOW_PATH,
    WorkflowConfig,
    build_workflow,
    detect_package_manager,
    detect_python_version,
    requirements_mention_deepeval,
)
from deepeval.config.settings import get_settings
from deepeval.confident.api import get_base_api_url
from deepeval.utils import is_in_ci_env

LINK_CI_HELP = (
    "Open a pull request that runs your last `deepeval test run` with GitHub "
    "Actions on every pull request and push to the default branch. Each run "
    "is linked to the repository on Confident AI's CI/CD page. Uses your own "
    "git and GitHub CLI (`gh`) login; no GitHub token is sent to Confident AI."
)

DEFAULT_BRANCH_NAME = "deepeval/link-ci-cd"
COMMIT_MESSAGE = "Run deepeval tests on every pull request"
CONFIDENT_API_KEY_SECRET = "CONFIDENT_API_KEY"
DEFAULT_JUDGE_SECRET = "OPENAI_API_KEY"
FORWARDED_SETTINGS = ("CONFIDENT_BASE_URL", "CONFIDENT_REGION")
TEST_RUN_COMMAND = "deepeval test run"
RENAMED_SECRET_PREFIX = "DEEPEVAL_"
RESERVED_SECRET_PREFIX = "GITHUB_"
SECRET_NAME_PATTERN = re.compile(r"[A-Z_][A-Z0-9_]*")
REPOSITORY_SECRETS_SCOPE = "secrets"
ORGANIZATION_SECRETS_SCOPE = "organization-secrets"

DONE = "[rgb(5,245,141)]✓[/rgb(5,245,141)]"
WARNING = "[bold yellow]⚠[/bold yellow]"
INDENT = "   "

console = Console(highlight=False, emoji=False)
error_console = Console(stderr=True, highlight=False, emoji=False)


@dataclass(frozen=True)
class ExistingWorkflow:
    path: str
    default_branch: str


class ExistingSecretChoice(Enum):
    RENAME = "rename"
    KEEP = "keep"
    OVERWRITE = "overwrite"


@dataclass(frozen=True)
class ExistingSecrets:
    repository: FrozenSet[str]
    organization: FrozenSet[str]

    def __contains__(self, name: object) -> bool:
        return name in self.repository or name in self.organization


@dataclass(frozen=True)
class SecretPlan:
    sources: Dict[str, str]
    values: Dict[str, str]
    missing: List[str]


@dataclass(frozen=True)
class LinkCiPlan:
    root: Path
    repository: GitHubRepository
    default_branch: str
    upload_url: str
    render_workflow: Callable[[Dict[str, str]], str]
    test_run_args: List[str]
    test_files: List[str]
    secret_names: List[str]
    secret_values: Dict[str, str]


def _local_api_keys() -> Dict[str, str]:
    settings = get_settings()
    keys: Dict[str, str] = {}
    for name in type(settings).model_fields:
        if not name.endswith("_API_KEY"):
            continue
        value = getattr(settings, name, None)
        if value is None:
            continue
        secret = (
            value.get_secret_value()
            if hasattr(value, "get_secret_value")
            else str(value)
        )
        if secret:
            keys[name] = secret
    return keys


def _forwarded_env() -> Dict[str, str]:
    settings = get_settings()
    env: Dict[str, str] = {}
    for name in FORWARDED_SETTINGS:
        value = getattr(settings, name, None)
        if value:
            env[name] = str(value)
    return env


def _secret_names(local_keys: Dict[str, str]) -> List[str]:
    judge_keys = sorted(
        name for name in local_keys if name != CONFIDENT_API_KEY_SECRET
    )
    return [CONFIDENT_API_KEY_SECRET, *(judge_keys or [DEFAULT_JUDGE_SECRET])]


def _unchanged_sources(secret_names: List[str]) -> Dict[str, str]:
    return {name: name for name in secret_names}


def _render_workflow(config: WorkflowConfig, sources: Dict[str, str]) -> str:
    return build_workflow(replace(config, secret_sources=sources))


def _uncommitted_test_files(
    root: Path, cwd: Path, default_ref: str, test_path: str
) -> List[str]:
    absolute = (cwd / test_path).resolve()
    try:
        relative = absolute.relative_to(root).as_posix()
    except ValueError as e:
        raise LinkCiError(
            f"{test_path} is outside the repository at {root}."
        ) from e
    if exists_on_ref(root, default_ref, relative):
        return []
    if absolute.is_file():
        return [relative]
    listed = run_git(
        [
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            relative,
        ],
        root,
    )
    return [line for line in listed.splitlines() if line]


def _repository_ref(repository: GitHubRepository) -> str:
    return f"{repository.host}/{repository.full_name}"


def _free_branch_name(root: Path, branch: str) -> str:
    taken = list_remote_branches(root)
    suffix = 2
    while f"{branch}-{suffix}" in taken:
        suffix += 1
    return f"{branch}-{suffix}"


def _find_open_pull_request(
    repository: GitHubRepository, branch: str
) -> Optional[str]:
    gh = find_authenticated_gh(repository)
    if gh is None:
        return None
    result = run_gh(
        gh,
        [
            "pr",
            "list",
            "--repo",
            _repository_ref(repository),
            "--head",
            branch,
            "--state",
            "open",
            "--json",
            "url",
            "--jq",
            ".[].url",
        ],
    )
    if result.returncode != 0:
        return None
    urls = result.stdout.split()
    return urls[0] if urls else None


def _assert_branch_available(
    root: Path, repository: GitHubRepository, branch: str
) -> None:
    if not remote_branch_exists(root, branch):
        return
    alternative = f"--branch {_free_branch_name(root, branch)}"
    pull_request = _find_open_pull_request(repository, branch)
    if pull_request:
        raise LinkCiError(
            f"The branch {branch} already exists on origin, with the open "
            f"pull request {pull_request}. Merge or close it, or pass another "
            f"branch, for example {alternative}."
        )
    raise LinkCiError(
        f"The branch {branch} already exists on origin. Delete it if it's "
        "left over from an earlier run, or pass another branch, for example "
        f"{alternative}."
    )


def _plan(
    cwd: Path, test_file_or_directory: Optional[str], branch: str
) -> Union[LinkCiPlan, ExistingWorkflow]:
    root = find_repository_root(cwd)
    if root is None:
        raise LinkCiError(
            "Run `deepeval link-ci` inside the git repository your tests live in."
        )
    repository = find_github_repository(root)
    if repository is None:
        raise LinkCiError(
            "The `origin` remote of this repository isn't on GitHub. "
            "`deepeval link-ci` only sets up GitHub Actions for now."
        )

    test_run_args = (
        [test_file_or_directory]
        if test_file_or_directory
        else load_test_run_args()
    )
    if not test_run_args:
        raise LinkCiError(
            "No test run found in this directory. Run "
            "`deepeval test run <path>` first, or pass the path: "
            "`deepeval link-ci <path>`."
        )
    test_path = test_run_args[0].split("::", 1)[0]
    if not (cwd / test_path).exists():
        raise LinkCiError(f"{test_path} doesn't exist in {cwd}.")

    default_branch = find_default_branch(root)
    run_git(["fetch", "origin", default_branch], root)
    default_ref = f"origin/{default_branch}"
    existing_workflows = find_workflows_on_ref_containing(
        root, default_ref, TEST_RUN_COMMAND
    )
    if exists_on_ref(root, default_ref, WORKFLOW_PATH):
        existing_workflows = [WORKFLOW_PATH]
    if existing_workflows:
        return ExistingWorkflow(
            path=existing_workflows[0], default_branch=default_branch
        )
    _assert_branch_available(root, repository, branch)

    local_keys = _local_api_keys()
    secret_names = _secret_names(local_keys)
    working_directory = (
        ""
        if cwd.resolve() == root
        else cwd.resolve().relative_to(root).as_posix()
    )
    package_manager = detect_package_manager(cwd)
    config = WorkflowConfig(
        default_branch=default_branch,
        python_version=detect_python_version(cwd, root),
        package_manager=package_manager,
        test_run_args=test_run_args,
        secret_sources=_unchanged_sources(secret_names),
        working_directory=working_directory,
        env=_forwarded_env(),
        requirements_mention_deepeval=requirements_mention_deepeval(cwd),
    )
    return LinkCiPlan(
        root=root,
        repository=repository,
        default_branch=default_branch,
        upload_url=get_base_api_url(),
        render_workflow=partial(_render_workflow, config),
        test_run_args=test_run_args,
        test_files=_uncommitted_test_files(root, cwd, default_ref, test_path),
        secret_names=secret_names,
        secret_values={
            name: local_keys[name]
            for name in secret_names
            if name in local_keys
        },
    )


def _confirm(message: str, yes: bool) -> bool:
    return yes or prompt_confirm(message)


def _join(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _link(url: str) -> str:
    return f"[link={url}]{escape(url)}[/link]"


def _test_run_command(plan: LinkCiPlan) -> str:
    return shlex.join(["deepeval", "test", "run", *plan.test_run_args])


def _status(message: str):
    return console.status(
        message, spinner="dots", spinner_style=CONFIDENT_PURPLE
    )


def _print_plan(plan: LinkCiPlan) -> None:
    default_branch = plan.default_branch
    console.print(
        "\n🔗 Setting up GitHub Actions for "
        f"[bold]{escape(plan.repository.full_name)}[/bold]\n"
    )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    grid.add_row("Runs", f"[bold cyan]{escape(_test_run_command(plan))}[/]")
    grid.add_row(
        "On",
        f"every pull request into {escape(default_branch)} and every push "
        f"to {escape(default_branch)}",
    )
    grid.add_row("Uploads to", escape(plan.upload_url))
    grid.add_row("Workflow", escape(WORKFLOW_PATH))
    grid.add_row("Secrets", escape(", ".join(plan.secret_names)))
    console.print(Padding(grid, (0, 0, 0, len(INDENT)), expand=False))
    console.print()


def _confirm_test_files(plan: LinkCiPlan, yes: bool) -> List[str]:
    test_files = plan.test_files
    if not test_files:
        return []
    files = _join(test_files)
    one = len(test_files) == 1
    pronoun = "it" if one else "them"
    if _confirm(
        f"{files} {'is' if one else 'are'} not on {plan.default_branch} yet, "
        f"so CI can't run {pronoun}. Add {pronoun} to the pull request?",
        yes,
    ):
        return test_files
    console.print(
        f"{WARNING} Leaving {escape(files)} out. CI fails until "
        f"{pronoun} {'is' if one else 'are'} on "
        f"{escape(plan.default_branch)}.",
        soft_wrap=True,
    )
    return []


def _assert_gh_token_accepted(repository: GitHubRepository) -> None:
    variable = find_gh_token_variable(repository.host)
    if variable is None or find_gh() is None:
        return
    raise LinkCiError(
        f"gh couldn't sign in to {repository.host} with the {variable} in your "
        "environment, which it uses ahead of your own login, so link-ci can't "
        "set secrets or open the pull request. deepeval also loads the .env "
        "files in this directory, so it may come from one. Unset or replace "
        f"{variable}, then run this again."
    )


def _choose_secrets(plan: LinkCiPlan, yes: bool) -> LinkCiPlan:
    judge_keys = [
        name for name in plan.secret_values if name != CONFIDENT_API_KEY_SECRET
    ]
    if yes or len(judge_keys) <= 1:
        return plan
    chosen = prompt_checkbox(
        "Which of your local keys do your tests use in CI? The workflow gets "
        f"{CONFIDENT_API_KEY_SECRET} and the ones you pick.",
        [(name, name) for name in judge_keys],
        min_selections=0,
    )
    left_out = set(judge_keys) - set(chosen)
    return replace(
        plan,
        secret_names=[
            name for name in plan.secret_names if name not in left_out
        ],
        secret_values={
            name: value
            for name, value in plan.secret_values.items()
            if name not in left_out
        },
    )


def _list_secret_names(
    gh: str, repository: GitHubRepository, scope: str
) -> Optional[FrozenSet[str]]:
    args = [
        "api",
        f"repos/{repository.full_name}/actions/{scope}",
        "--paginate",
        "--jq",
        ".secrets[].name",
    ]
    if repository.host != "github.com":
        args += ["--hostname", repository.host]
    result = run_gh(gh, args)
    if result.returncode != 0:
        return None
    return frozenset(
        line.strip().upper() for line in result.stdout.splitlines() if line
    )


def _find_existing_secrets(
    gh: str, repository: GitHubRepository
) -> Optional[ExistingSecrets]:
    repository_secrets = _list_secret_names(
        gh, repository, REPOSITORY_SECRETS_SCOPE
    )
    if repository_secrets is None:
        return None
    organization_secrets = _list_secret_names(
        gh, repository, ORGANIZATION_SECRETS_SCOPE
    )
    return ExistingSecrets(
        repository=repository_secrets,
        organization=organization_secrets or frozenset(),
    )


def _workflows_using_secret(workflows: Dict[str, str], name: str) -> List[str]:
    secret = re.escape(name)
    pattern = re.compile(
        rf"secrets\s*(?:\.\s*{secret}\b|\[\s*['\"]{secret}['\"]\s*\])",
        re.IGNORECASE,
    )
    return [
        path for path, content in workflows.items() if pattern.search(content)
    ]


def _describe_existing_secret(
    repository: GitHubRepository,
    existing: ExistingSecrets,
    name: str,
    used_by: List[str],
) -> str:
    where = (
        f"a secret of {repository.full_name}"
        if name in existing.repository
        else f"an organization secret available to {repository.full_name}"
    )
    usage = f", used by {_join(used_by)}" if used_by else ""
    return f"{name} is already {where}{usage}."


def _choose_for_existing_secret(
    description: str, existing: ExistingSecrets, name: str
) -> ExistingSecretChoice:
    keep = "Keep the existing secret"
    if name == CONFIDENT_API_KEY_SECRET:
        keep += " (only if it's this project's API key)"
    overwrite = (
        "Overwrite it"
        if name in existing.repository
        else "Add yours as a repository secret, which overrides it here"
    )
    return prompt_select(
        f"{description} What should link-ci do with your local {name}?",
        [
            ("Save yours under a new name", ExistingSecretChoice.RENAME),
            (keep, ExistingSecretChoice.KEEP),
            (overwrite, ExistingSecretChoice.OVERWRITE),
        ],
    )


def _default_secret_name(name: str, taken: Set[str]) -> str:
    candidate = f"{RENAMED_SECRET_PREFIX}{name}"
    suffix = 2
    while candidate in taken:
        candidate = f"{RENAMED_SECRET_PREFIX}{name}_{suffix}"
        suffix += 1
    return candidate


def _secret_name_problem(name: str, taken: Set[str]) -> Optional[str]:
    if not SECRET_NAME_PATTERN.fullmatch(name):
        return (
            "Secret names can only contain letters, numbers and underscores, "
            "and can't start with a number."
        )
    if name.startswith(RESERVED_SECRET_PREFIX):
        return f"Secret names can't start with {RESERVED_SECRET_PREFIX}."
    if name in taken:
        return f"{name} is already in use. Choose another name."
    return None


def _ask_secret_name(name: str, taken: Set[str]) -> str:
    default = _default_secret_name(name, taken)
    while True:
        candidate = prompt_text(
            f"Name of the new secret for your {name}", default=default
        )
        candidate = candidate.strip().upper()
        problem = _secret_name_problem(candidate, taken)
        if problem is None:
            return candidate
        console.print(f"{WARNING} {escape(problem)}", soft_wrap=True)


def _plan_secrets(gh: Optional[str], plan: LinkCiPlan, yes: bool) -> SecretPlan:
    names = plan.secret_names
    unchanged = _unchanged_sources(names)
    if gh is None:
        return SecretPlan(sources=unchanged, values={}, missing=list(names))
    with _status("Checking the repository's secrets..."):
        existing = _find_existing_secrets(gh, plan.repository)
    if existing is None:
        console.print(
            f"{WARNING} Couldn't check which secrets "
            f"{escape(plan.repository.full_name)} already has, so link-ci "
            "leaves them alone.",
            soft_wrap=True,
        )
        return SecretPlan(sources=unchanged, values={}, missing=list(names))
    missing = [name for name in names if name not in existing]
    if not plan.secret_values or not _confirm(
        f"Copy your local {_join(list(plan.secret_values))} to the "
        f"repository secrets of {plan.repository.full_name} with gh?",
        yes,
    ):
        return SecretPlan(sources=unchanged, values={}, missing=missing)

    workflows = read_workflows_on_ref(
        plan.root, f"origin/{plan.default_branch}"
    )
    taken = {*existing.repository, *existing.organization, *names}
    sources = dict(unchanged)
    values: Dict[str, str] = {}
    for name, value in plan.secret_values.items():
        if name not in existing:
            values[name] = value
            continue
        description = _describe_existing_secret(
            plan.repository,
            existing,
            name,
            _workflows_using_secret(workflows, name),
        )
        choice = (
            ExistingSecretChoice.RENAME
            if yes
            else _choose_for_existing_secret(description, existing, name)
        )
        if choice is ExistingSecretChoice.KEEP:
            continue
        if choice is ExistingSecretChoice.OVERWRITE:
            values[name] = value
            continue
        renamed = (
            _default_secret_name(name, taken)
            if yes
            else _ask_secret_name(name, taken)
        )
        taken.add(renamed)
        sources[name] = renamed
        values[renamed] = value
        if yes:
            console.print(
                f"{WARNING} {escape(description)} Your local {escape(name)} "
                f"goes in a new secret, {escape(renamed)}, and the workflow "
                "reads it from there.",
                soft_wrap=True,
            )
    return SecretPlan(
        sources=sources,
        values=values,
        missing=[name for name in missing if name not in plan.secret_values],
    )


def _apply_secrets(
    gh: Optional[str], plan: LinkCiPlan, secrets: SecretPlan
) -> List[str]:
    if gh is None or not secrets.values:
        return secrets.missing
    with _status("Setting repository secrets..."):
        failed = _set_secrets(gh, plan.repository, secrets.values)
    shared = [name for name in secrets.values if name not in failed]
    if shared:
        console.print(
            f"{DONE} Set {escape(_join(shared))} on "
            f"{escape(plan.repository.full_name)}",
            soft_wrap=True,
        )
    return secrets.missing + failed


def _open_pull_request(gh: str, plan: LinkCiPlan, branch: str) -> Optional[str]:
    result = run_gh(
        gh,
        [
            "pr",
            "create",
            "--repo",
            _repository_ref(plan.repository),
            "--base",
            plan.default_branch,
            "--head",
            branch,
            "--title",
            COMMIT_MESSAGE,
            "--body",
            _pull_request_body(plan),
        ],
    )
    if result.returncode != 0:
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1] if lines else None


def _pull_request_label(url: str) -> str:
    number = url.rstrip("/").rsplit("/", 1)[-1]
    return f"pull request #{number}" if number.isdigit() else "pull request"


def _set_secrets(
    gh: str, repository: GitHubRepository, values: Dict[str, str]
) -> List[str]:
    failed = []
    for name, value in values.items():
        result = run_gh(
            gh,
            ["secret", "set", name, "--repo", _repository_ref(repository)],
            input=value,
        )
        if result.returncode != 0:
            failed.append(name)
    return failed


def _push_branch(
    plan: LinkCiPlan, branch: str, workflow: str, test_files: List[str]
) -> None:
    parent = Path(tempfile.mkdtemp(prefix="deepeval-link-ci-"))
    worktree = parent / "worktree"
    created = False
    try:
        run_git(
            [
                "worktree",
                "add",
                "--detach",
                str(worktree),
                f"origin/{plan.default_branch}",
            ],
            plan.root,
        )
        created = True
        workflow_file = worktree / WORKFLOW_PATH
        workflow_file.parent.mkdir(parents=True, exist_ok=True)
        workflow_file.write_text(workflow, encoding="utf-8")
        for relative in test_files:
            destination = worktree / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plan.root / relative, destination)
        run_git(["add", "--", WORKFLOW_PATH, *test_files], worktree)
        run_git(["commit", "-m", COMMIT_MESSAGE], worktree)
        run_git(["push", "origin", f"HEAD:refs/heads/{branch}"], worktree)
    finally:
        if created:
            try:
                run_git(
                    ["worktree", "remove", "--force", str(worktree)], plan.root
                )
            except LinkCiError:
                pass
        shutil.rmtree(parent, ignore_errors=True)


def _pull_request_body(plan: LinkCiPlan) -> str:
    command = _test_run_command(plan)
    return "\n".join(
        [
            f"Runs `{command}` with GitHub Actions on every pull request and "
            f"on every push to `{plan.default_branch}`. A failing test fails "
            "the check, and each run is listed under this repository on "
            "Confident AI's CI/CD page.",
            "",
            "Before merging:",
            "- Make sure the tests call your app to produce `actual_output`. "
            "A hard-coded `actual_output` is scored the same way on every "
            "run, so it can't catch a regression.",
            "- Add any other keys your app needs as repository secrets and "
            "to the workflow's `env`.",
            "- Check that the install step installs your app's dependencies.",
            "",
            "Pull requests from forks don't get repository secrets, so their "
            "runs aren't uploaded to Confident AI.",
        ]
    )


def link_ci_command(
    test_file_or_directory: Optional[str] = typer.Argument(
        None,
        help="The tests to run in CI. Defaults to the tests of your last "
        "`deepeval test run` in this directory, with the same options.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Answer yes to every prompt: include uncommitted test files and "
        "copy every local API key to the repository secrets with gh. A secret "
        "the repository already has is saved under a new name instead of "
        "overwritten.",
    ),
    branch: str = typer.Option(
        DEFAULT_BRANCH_NAME,
        "--branch",
        help="The branch to open the pull request from.",
    ),
) -> None:
    cwd = Path.cwd()
    try:
        with _status("Checking your repository..."):
            plan = _plan(cwd, test_file_or_directory, branch)
        if isinstance(plan, ExistingWorkflow):
            console.print(
                f"{DONE} {escape(plan.path)} on "
                f"{escape(plan.default_branch)} already runs "
                f"[bold cyan]{TEST_RUN_COMMAND}[/bold cyan] in GitHub "
                "Actions, so there's nothing to set up.",
                soft_wrap=True,
            )
            return

        _print_plan(plan)
        gh = find_authenticated_gh(plan.repository)
        if gh is None:
            _assert_gh_token_accepted(plan.repository)
        test_files = _confirm_test_files(plan, yes)
        plan = _choose_secrets(plan, yes)
        secrets = _plan_secrets(gh, plan, yes)
        missing_secrets = _apply_secrets(gh, plan, secrets)

        with _status(f"Pushing {escape(branch)}..."):
            _push_branch(
                plan, branch, plan.render_workflow(secrets.sources), test_files
            )
        console.print(
            f"{DONE} Pushed {escape(_join([WORKFLOW_PATH, *test_files]))} "
            f"to {escape(branch)}",
            soft_wrap=True,
        )

        pull_request_url = None
        if gh:
            with _status("Opening the pull request..."):
                pull_request_url = _open_pull_request(gh, plan, branch)
    except LinkCiError as e:
        error_console.print(f"❌ {escape(str(e))}", soft_wrap=True)
        raise typer.Exit(code=1)
    except (typer.Abort, AuthFlowError):
        console.print("\nCancelled. Nothing was pushed.")
        raise typer.Exit(code=1)

    if pull_request_url:
        console.print(
            f"{DONE} Opened {_pull_request_label(pull_request_url)}",
            soft_wrap=True,
        )
    if missing_secrets:
        console.print(
            f"\n{WARNING} Add {escape(', '.join(missing_secrets))} as "
            "repository secrets before the first run:\n"
            f"{INDENT}{_link(plan.repository.secrets_url)}",
            soft_wrap=True,
        )
    next_step, url = (
        ("merge the pull request", pull_request_url)
        if pull_request_url
        else (
            "open the pull request and merge it",
            plan.repository.compare_url(plan.default_branch, branch),
        )
    )
    console.print(
        f"\n🎉 One step to go: {next_step}.\n"
        f"{INDENT}{_link(url)}\n"
        f"{INDENT}Then every pull request runs your tests, and each run "
        "shows on Confident AI's CI/CD page.",
        soft_wrap=True,
    )


def _is_interactive_terminal() -> bool:
    return sys.stdout.isatty() and sys.stdin.isatty()


def _working_tree_runs_deepeval_in_ci(root: Path) -> bool:
    if (root / WORKFLOW_PATH).exists():
        return True
    workflows = root / ".github" / "workflows"
    for path in [*workflows.glob("*.yml"), *workflows.glob("*.yaml")]:
        try:
            if TEST_RUN_COMMAND in path.read_text(encoding="utf-8"):
                return True
        except OSError:
            continue
    return False


def print_link_ci_hint() -> None:
    """One line after a local `deepeval test run`, until a workflow in the
    repository runs `deepeval test run`. Silent in CI, in scripts, and
    outside a GitHub repository."""
    try:
        if not _is_interactive_terminal() or is_in_ci_env():
            return
        root = find_repository_root(Path.cwd())
        if root is None or _working_tree_runs_deepeval_in_ci(root):
            return
        if find_github_repository(root) is None:
            return
    except Exception:
        return
    console.print(
        "\n» Run [bold cyan]deepeval link-ci[/bold cyan] to run these tests "
        "on every pull request with GitHub Actions.",
        soft_wrap=True,
    )
