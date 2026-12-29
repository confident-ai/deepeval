"""`deepeval link-ci`: open a pull request that adds a GitHub Actions workflow
linked to the repository on Confident AI's CI/CD page. By default the workflow
runs `deepeval test run` on every pull request; with `--dataset` or
`--evaluator-collection` it runs Confident AI's eval gate, which scores your app
on a dataset with an evaluator collection and compares it to the default
branch."""

import os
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
    Tuple,
    Union,
)
from urllib.parse import urlsplit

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
    login_gh,
    read_workflows_on_ref,
    remote_branch_exists,
    run_gh,
    run_git,
)
from deepeval.cli.link_ci.invocation import load_test_run_args
from deepeval.cli.link_ci.constants import (
    COMMIT_MESSAGE,
    CONFIDENT_API_KEY_SECRET,
    DEFAULT_BRANCH_NAME,
    DEFAULT_JUDGE_SECRET,
    EVAL_GATE_ACTION_NAME,
    EVAL_GATE_COMMIT_MESSAGE,
    EVAL_GATE_ENTRYPOINT,
    EVAL_GATE_ENTRYPOINT_PATH,
    EVAL_GATE_RUN_SIGNATURE,
    EVAL_GATE_WORKFLOW_PATH,
    MULTI_TURN_EVAL_GATE_ENTRYPOINT,
    MULTI_TURN_EVAL_GATE_RUN_SIGNATURE,
    TEST_RUN_COMMAND,
    WORKFLOW_PATH,
)
from deepeval.cli.link_ci.workflow import (
    EvalGateWorkflowConfig,
    WorkflowConfig,
    build_eval_gate_workflow,
    build_workflow,
    detect_package_manager,
    detect_python_version,
    requirements_mention_deepeval,
)
from deepeval.config.settings import get_settings
from deepeval.confident.api import (
    Api,
    Endpoints,
    HttpMethods,
    get_base_api_url,
    get_confident_api_key,
)
from deepeval.utils import is_in_ci_env

LINK_CI_HELP = (
    "Open a pull request that runs your last `deepeval test run` with GitHub "
    "Actions on every pull request and push to the default branch. Each run "
    "is linked to the repository on Confident AI's CI/CD page. With "
    "`--dataset` or `--evaluator-collection`, the pull request adds Confident "
    "AI's eval gate instead, which scores your app on a dataset with an "
    "evaluator collection on every pull request. Uses your own git and "
    "GitHub CLI (`gh`) login; no GitHub token is sent to Confident AI."
)

GITHUB_APP_SOURCE = "INTEGRATION"
CONFIDENT_BASE_URL_SETTING = "CONFIDENT_BASE_URL"
FORWARDED_SETTINGS = (CONFIDENT_BASE_URL_SETTING, "CONFIDENT_REGION")
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
GH_INSTALL_URL = "https://cli.github.com"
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
class RepositoryContext:
    root: Path
    repository: GitHubRepository
    default_branch: str

    @property
    def default_ref(self) -> str:
        return f"origin/{self.default_branch}"


@dataclass(frozen=True)
class ExistingWorkflow:
    path: str
    default_branch: str


@dataclass(frozen=True)
class EvalGateOptions:
    dataset_alias: Optional[str]
    dataset_version: Optional[str]
    evaluator_collection: Optional[str]


@dataclass(frozen=True)
class ConnectedRepository:
    ci_cd_page: Optional[str]
    multi_turn: bool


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
    heading: str
    summary: List[Tuple[str, str]]
    workflow_path: str
    render_workflow: Callable[[Dict[str, str]], str]
    generated_files: Dict[str, str]
    local_files: List[str]
    secret_names: List[str]
    secret_values: Dict[str, str]
    commit_message: str
    pull_request_body: str
    warnings: List[str]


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


def _is_local_url(url: str) -> bool:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    return host is not None and host.lower() in LOCAL_HOSTS


def _upload_destination() -> str:
    url = get_base_api_url()
    return (
        "Confident AI's hosted backend" if _is_local_url(url) else escape(url)
    )


def _forwarded_env() -> Tuple[Dict[str, str], List[str]]:
    settings = get_settings()
    env: Dict[str, str] = {}
    warnings: List[str] = []
    for name in FORWARDED_SETTINGS:
        value = getattr(settings, name, None)
        if not value:
            continue
        if name == CONFIDENT_BASE_URL_SETTING and _is_local_url(str(value)):
            warnings.append(
                f"{name} is {value}, which GitHub Actions can't reach, so the "
                "workflow leaves it out and CI uploads to Confident AI's "
                f"hosted backend. Set {name} to a URL CI can reach to use "
                "your own backend."
            )
            continue
        env[name] = str(value)
    return env, warnings


def _secret_names(local_keys: Dict[str, str]) -> List[str]:
    judge_keys = sorted(
        name for name in local_keys if name != CONFIDENT_API_KEY_SECRET
    )
    return [CONFIDENT_API_KEY_SECRET, *(judge_keys or [DEFAULT_JUDGE_SECRET])]


def _secret_values(
    local_keys: Dict[str, str], secret_names: List[str]
) -> Dict[str, str]:
    return {
        name: local_keys[name] for name in secret_names if name in local_keys
    }


def _unchanged_sources(secret_names: List[str]) -> Dict[str, str]:
    return {name: name for name in secret_names}


def _render_workflow(config: WorkflowConfig, sources: Dict[str, str]) -> str:
    return build_workflow(replace(config, secret_sources=sources))


def _render_eval_gate_workflow(
    config: EvalGateWorkflowConfig, sources: Dict[str, str]
) -> str:
    return build_eval_gate_workflow(
        replace(
            config,
            api_key_secret=sources[CONFIDENT_API_KEY_SECRET],
            secret_sources={
                name: source
                for name, source in sources.items()
                if name != CONFIDENT_API_KEY_SECRET
            },
        )
    )


def _uncommitted_files(
    root: Path, cwd: Path, default_ref: str, path: str
) -> List[str]:
    absolute = (cwd / path).resolve()
    try:
        relative = absolute.relative_to(root).as_posix()
    except ValueError as e:
        raise LinkCiError(f"{path} is outside the repository at {root}.") from e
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


def _working_directory(cwd: Path, root: Path) -> str:
    return (
        ""
        if cwd.resolve() == root
        else cwd.resolve().relative_to(root).as_posix()
    )


def _find_repository(cwd: Path) -> RepositoryContext:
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
    default_branch = find_default_branch(root)
    run_git(["fetch", "origin", default_branch], root)
    return RepositoryContext(
        root=root, repository=repository, default_branch=default_branch
    )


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


def _assert_branch_available(context: RepositoryContext, branch: str) -> None:
    if not remote_branch_exists(context.root, branch):
        return
    alternative = f"--branch {_free_branch_name(context.root, branch)}"
    pull_request = _find_open_pull_request(context.repository, branch)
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
    context = _find_repository(cwd)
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
    # The workflow runs on another machine, where this directory doesn't exist.
    if Path(test_path).is_absolute():
        absolute = Path(test_path).resolve()
        if not absolute.is_relative_to(context.root):
            raise LinkCiError(
                f"{test_path} is outside the repository at {context.root}."
            )
        relative = Path(os.path.relpath(absolute, cwd.resolve())).as_posix()
        test_run_args = [
            relative + test_run_args[0][len(test_path) :],
            *test_run_args[1:],
        ]
        test_path = relative

    root = context.root
    default_branch = context.default_branch
    existing_workflows = find_workflows_on_ref_containing(
        root, context.default_ref, TEST_RUN_COMMAND
    )
    if exists_on_ref(root, context.default_ref, WORKFLOW_PATH):
        existing_workflows = [WORKFLOW_PATH]
    if existing_workflows:
        return ExistingWorkflow(
            path=existing_workflows[0], default_branch=default_branch
        )
    _assert_branch_available(context, branch)

    local_keys = _local_api_keys()
    secret_names = _secret_names(local_keys)
    env, warnings = _forwarded_env()
    command = shlex.join(["deepeval", "test", "run", *test_run_args])
    config = WorkflowConfig(
        default_branch=default_branch,
        python_version=detect_python_version(cwd, root),
        package_manager=detect_package_manager(cwd),
        test_run_args=test_run_args,
        secret_sources=_unchanged_sources(secret_names),
        working_directory=_working_directory(cwd, root),
        env=env,
        requirements_mention_deepeval=requirements_mention_deepeval(cwd),
    )
    return LinkCiPlan(
        root=root,
        repository=context.repository,
        default_branch=default_branch,
        heading="Setting up GitHub Actions for",
        summary=[
            ("Runs", f"[bold cyan]{escape(command)}[/]"),
            (
                "On",
                f"every pull request into {escape(default_branch)} and every "
                f"push to {escape(default_branch)}",
            ),
            ("Uploads to", _upload_destination()),
            ("Workflow", escape(WORKFLOW_PATH)),
            ("Secrets", escape(", ".join(secret_names))),
        ],
        workflow_path=WORKFLOW_PATH,
        render_workflow=partial(_render_workflow, config),
        generated_files={},
        local_files=_uncommitted_files(
            root, cwd, context.default_ref, test_path
        ),
        secret_names=secret_names,
        secret_values=_secret_values(local_keys, secret_names),
        commit_message=COMMIT_MESSAGE,
        pull_request_body=_pull_request_body(command, default_branch),
        warnings=warnings,
    )


def _find_eval_gate_workflow(context: RepositoryContext) -> Optional[str]:
    if exists_on_ref(
        context.root, context.default_ref, EVAL_GATE_WORKFLOW_PATH
    ):
        return EVAL_GATE_WORKFLOW_PATH
    workflows = find_workflows_on_ref_containing(
        context.root, context.default_ref, EVAL_GATE_ACTION_NAME
    )
    return workflows[0] if workflows else None


def _plan_eval_gate(
    cwd: Path, context: RepositoryContext, options: EvalGateOptions
) -> LinkCiPlan:
    root = context.root
    default_branch = context.default_branch
    local_keys = _local_api_keys()
    secret_names = _secret_names(local_keys)
    env, warnings = _forwarded_env()
    config = EvalGateWorkflowConfig(
        default_branch=default_branch,
        python_version=detect_python_version(cwd, root),
        package_manager=detect_package_manager(cwd),
        base_url=get_base_api_url(),
        api_key_secret=CONFIDENT_API_KEY_SECRET,
        secret_sources={},
        working_directory=_working_directory(cwd, root),
        env=env,
    )
    entrypoint_on_default_branch = exists_on_ref(
        root, context.default_ref, EVAL_GATE_ENTRYPOINT_PATH
    )
    entrypoint_is_local = (root / EVAL_GATE_ENTRYPOINT_PATH).is_file()
    generated_files = (
        {}
        if entrypoint_on_default_branch or entrypoint_is_local
        else {EVAL_GATE_ENTRYPOINT_PATH: EVAL_GATE_ENTRYPOINT}
    )
    local_files = (
        [EVAL_GATE_ENTRYPOINT_PATH]
        if entrypoint_is_local and not entrypoint_on_default_branch
        else []
    )
    return LinkCiPlan(
        root=root,
        repository=context.repository,
        default_branch=default_branch,
        heading="Setting up Confident AI's eval gate for",
        summary=[
            ("Dataset", _dataset_label(options)),
            (
                "Evaluator collection",
                (
                    escape(options.evaluator_collection)
                    if options.evaluator_collection
                    else "[dim]choose it on the CI/CD page[/]"
                ),
            ),
            (
                "On",
                f"every pull request into {escape(default_branch)}, scored "
                f"against the latest run on {escape(default_branch)}",
            ),
            ("Uploads to", _upload_destination()),
            ("Workflow", escape(EVAL_GATE_WORKFLOW_PATH)),
            ("Secrets", escape(", ".join(secret_names))),
        ],
        workflow_path=EVAL_GATE_WORKFLOW_PATH,
        render_workflow=partial(_render_eval_gate_workflow, config),
        generated_files=generated_files,
        local_files=local_files,
        secret_names=secret_names,
        secret_values=_secret_values(local_keys, secret_names),
        commit_message=EVAL_GATE_COMMIT_MESSAGE,
        pull_request_body=_eval_gate_pull_request_body(default_branch),
        warnings=warnings,
    )


def _dataset_label(options: EvalGateOptions) -> str:
    if not options.dataset_alias:
        return "[dim]choose it on the CI/CD page[/]"
    version = (
        f" [dim]({escape(options.dataset_version)})[/]"
        if options.dataset_version
        else " [dim](latest version)[/]"
    )
    return escape(options.dataset_alias) + version


def _confirm(message: str, yes: bool) -> bool:
    return yes or prompt_confirm(message)


def _join(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _link(url: str) -> str:
    return f"[link={url}]{escape(url)}[/link]"


def _status(message: str):
    return console.status(
        message, spinner="dots", spinner_style=CONFIDENT_PURPLE
    )


def _print_plan(plan: LinkCiPlan) -> None:
    console.print(
        f"\n🔗 {plan.heading} "
        f"[bold]{escape(plan.repository.full_name)}[/bold]\n"
    )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    for label, value in plan.summary:
        grid.add_row(label, value)
    console.print(Padding(grid, (0, 0, 0, len(INDENT)), expand=False))
    console.print()
    for warning in plan.warnings:
        console.print(f"{WARNING} {escape(warning)}", soft_wrap=True)


def _confirm_local_files(plan: LinkCiPlan, yes: bool) -> List[str]:
    local_files = plan.local_files
    if not local_files:
        return []
    files = _join(local_files)
    one = len(local_files) == 1
    pronoun = "it" if one else "them"
    if _confirm(
        f"{files} {'is' if one else 'are'} not on {plan.default_branch} yet, "
        f"so CI can't run {pronoun}. Add {pronoun} to the pull request?",
        yes,
    ):
        return local_files
    console.print(
        f"{WARNING} Leaving {escape(files)} out. CI fails until "
        f"{pronoun} {'is' if one else 'are'} on "
        f"{escape(plan.default_branch)}.",
        soft_wrap=True,
    )
    return []


def _resolve_gh(
    repository: GitHubRepository, yes: bool, required: bool
) -> Optional[str]:
    gh = find_authenticated_gh(repository)
    if gh:
        return gh
    installed = find_gh()
    if installed is None:
        if required:
            raise LinkCiError(
                "Connecting a dataset or evaluator collection needs the GitHub "
                f"CLI to look up {repository.full_name}. Install it from "
                f"{GH_INSTALL_URL}, run `gh auth login`, then run this again."
            )
        console.print(
            f"» Install the GitHub CLI ({GH_INSTALL_URL}) and run "
            "`gh auth login` to let link-ci set your secrets and open the "
            "pull request itself.",
            soft_wrap=True,
        )
        return None
    _assert_gh_token_accepted(repository)
    if (
        not yes
        and _is_interactive_terminal()
        and prompt_confirm(
            f"The GitHub CLI isn't logged in to {repository.host}. Log in now?"
        )
    ):
        login_gh(installed, repository.host)
        gh = find_authenticated_gh(repository)
        if gh:
            return gh
    if required:
        raise LinkCiError(
            "Log in to the GitHub CLI with "
            f"`gh auth login --hostname {repository.host}`, then run this "
            "again. Connecting a dataset or evaluator collection uses it to "
            f"look up {repository.full_name}."
        )
    return None


def _find_repository_id(gh: str, repository: GitHubRepository) -> int:
    args = ["api", f"repos/{repository.full_name}", "--jq", ".id"]
    if repository.host != "github.com":
        args += ["--hostname", repository.host]
    result = run_gh(gh, args)
    repository_id = result.stdout.strip()
    if result.returncode != 0 or not repository_id.isdigit():
        detail = (result.stderr or result.stdout).strip()
        raise LinkCiError(
            f"Couldn't look up {repository.full_name} on {repository.host} "
            f"with gh: {detail}"
        )
    return int(repository_id)


def _register_repository(
    context: RepositoryContext,
    repository_id: int,
    options: EvalGateOptions,
    pull_request_number: Optional[int] = None,
) -> ConnectedRepository:
    repository = context.repository
    body = {
        "repoId": repository_id,
        "owner": repository.owner,
        "name": repository.name,
        "defaultBranch": context.default_branch,
    }
    if options.dataset_alias:
        body["datasetAlias"] = options.dataset_alias
    if options.dataset_version:
        body["datasetVersion"] = options.dataset_version
    if options.evaluator_collection:
        body["evaluatorCollection"] = options.evaluator_collection
    if pull_request_number is not None:
        body["linkPullRequestNumber"] = pull_request_number
    try:
        data, link = Api().send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.EVAL_GATE_REPOSITORIES_ENDPOINT,
            body=body,
        )
    except Exception as e:
        raise LinkCiError(
            f"Confident AI couldn't connect {repository.full_name}: {e}"
        ) from e
    return ConnectedRepository(
        ci_cd_page=link,
        multi_turn=(data or {}).get("multiTurn") is True,
    )


def _assert_repository_linkable(
    context: RepositoryContext, repository_id: int
) -> None:
    repository = context.repository
    try:
        data, _ = Api().send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.EVAL_GATE_REPOSITORY_ENDPOINT,
            url_params={"repoId": repository_id},
        )
    except Exception as e:
        raise LinkCiError(
            f"Confident AI couldn't connect {repository.full_name}: {e}"
        ) from e
    if (data or {}).get("source") == GITHUB_APP_SOURCE:
        raise LinkCiError(
            f"{repository.full_name} is connected to this project through the "
            "GitHub App. Change its dataset and evaluator collection on "
            "Confident AI's CI/CD page."
        )


def _assert_gh_token_accepted(repository: GitHubRepository) -> None:
    variable = find_gh_token_variable(repository.host)
    if variable is None:
        return
    raise LinkCiError(
        f"gh couldn't sign in to {repository.host} with the {variable} in your "
        "environment, which it uses ahead of your own login. deepeval also "
        "loads the .env files in this directory, so it may come from one. "
        f"Unset or replace {variable}, then run this again."
    )


def _choose_secrets(plan: LinkCiPlan, yes: bool) -> LinkCiPlan:
    judge_keys = [
        name for name in plan.secret_values if name != CONFIDENT_API_KEY_SECRET
    ]
    if yes or len(judge_keys) <= 1:
        return plan
    chosen = prompt_checkbox(
        "Which of your local keys does CI need? The workflow gets "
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
            plan.commit_message,
            "--body",
            plan.pull_request_body,
        ],
    )
    if result.returncode != 0:
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1] if lines else None


def _pull_request_number(url: str) -> Optional[int]:
    number = url.rstrip("/").rsplit("/", 1)[-1]
    return int(number) if number.isdigit() else None


def _pull_request_label(url: str) -> str:
    number = _pull_request_number(url)
    return "pull request" if number is None else f"pull request #{number}"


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


def _pushed_files(plan: LinkCiPlan, local_files: List[str]) -> List[str]:
    return [plan.workflow_path, *plan.generated_files, *local_files]


def _push_branch(
    plan: LinkCiPlan, branch: str, workflow: str, local_files: List[str]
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
        generated = {plan.workflow_path: workflow, **plan.generated_files}
        for relative, content in generated.items():
            destination = worktree / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        for relative in local_files:
            destination = worktree / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plan.root / relative, destination)
        run_git(["add", "--", *_pushed_files(plan, local_files)], worktree)
        run_git(["commit", "-m", plan.commit_message], worktree)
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


def _pull_request_body(command: str, default_branch: str) -> str:
    return "\n".join(
        [
            f"Runs `{command}` with GitHub Actions on every pull request and "
            f"on every push to `{default_branch}`. A failing test fails "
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


def _eval_gate_pull_request_body(
    default_branch: str, multi_turn: bool = False
) -> str:
    signature = (
        MULTI_TURN_EVAL_GATE_RUN_SIGNATURE
        if multi_turn
        else EVAL_GATE_RUN_SIGNATURE
    )
    calls = (
        f"simulates a conversation with `{signature}` in "
        f"`{EVAL_GATE_ENTRYPOINT_PATH}`"
        if multi_turn
        else f"calls `{signature}` in `{EVAL_GATE_ENTRYPOINT_PATH}`"
    )
    outputs = "conversations" if multi_turn else "outputs"
    reply = "reply" if multi_turn else "output"
    return "\n".join(
        [
            f"Adds Confident AI's eval gate (`{EVAL_GATE_WORKFLOW_PATH}`). "
            f"On every pull request into `{default_branch}` it {calls} "
            "for each golden in the "
            f"repository's dataset, Confident AI scores the {outputs} with the "
            "repository's evaluator collection, and the pull request is "
            f"compared against the latest run on `{default_branch}`. Every "
            f"push to `{default_branch}` refreshes that baseline, and each "
            "run is listed under this repository on Confident AI's CI/CD page.",
            "",
            "Before merging:",
            f"- Implement `{signature}` in `{EVAL_GATE_ENTRYPOINT_PATH}` so it "
            f"calls your app and returns its {reply} as a string.",
            "- Add the keys your app needs as repository secrets and to the "
            "job's `env`.",
            "- Check that the install step installs your app's dependencies.",
            "",
            "Pull requests from forks don't get repository secrets, so the "
            "gate can't run on them.",
        ]
    )


def _print_pull_request(
    plan: LinkCiPlan,
    branch: str,
    pull_request_url: Optional[str],
    missing_secrets: List[str],
) -> str:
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
    if pull_request_url:
        return (
            "\n🎉 One step to go: merge the pull request.\n"
            f"{INDENT}{_link(pull_request_url)}\n"
        )
    compare_url = plan.repository.compare_url(plan.default_branch, branch)
    return (
        "\n🎉 One step to go: open the pull request and merge it.\n"
        f"{INDENT}{_link(compare_url)}\n"
    )


def _push_and_open_pull_request(
    plan: LinkCiPlan,
    gh: Optional[str],
    branch: str,
    secrets: SecretPlan,
    local_files: List[str],
) -> Optional[str]:
    with _status(f"Pushing {escape(branch)}..."):
        _push_branch(
            plan, branch, plan.render_workflow(secrets.sources), local_files
        )
    console.print(
        f"{DONE} Pushed {escape(_join(_pushed_files(plan, local_files)))} "
        f"to {escape(branch)}",
        soft_wrap=True,
    )
    if gh is None:
        return None
    with _status("Opening the pull request..."):
        return _open_pull_request(gh, plan, branch)


def _link_unit_tests(
    cwd: Path, test_file_or_directory: Optional[str], yes: bool, branch: str
) -> None:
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
    gh = _resolve_gh(plan.repository, yes, required=False)
    local_files = _confirm_local_files(plan, yes)
    plan = _choose_secrets(plan, yes)
    secrets = _plan_secrets(gh, plan, yes)
    missing_secrets = _apply_secrets(gh, plan, secrets)
    pull_request_url = _push_and_open_pull_request(
        plan, gh, branch, secrets, local_files
    )
    closing = _print_pull_request(
        plan, branch, pull_request_url, missing_secrets
    )
    console.print(
        f"{closing}{INDENT}Then every pull request runs your tests, and each "
        "run shows on Confident AI's CI/CD page.",
        soft_wrap=True,
    )


def _assert_eval_gate_ready(options: EvalGateOptions) -> None:
    if options.dataset_version and not options.dataset_alias:
        raise LinkCiError(
            "--dataset-version pins a version of the dataset you pass with "
            "--dataset. Pass --dataset too."
        )
    if not get_confident_api_key():
        raise LinkCiError(
            "Log in to Confident AI first with `deepeval login`, so link-ci "
            "can connect this repository to your project."
        )
    base_url = get_base_api_url()
    if _is_local_url(base_url):
        raise LinkCiError(
            f"Confident AI's API is {base_url} here, which GitHub Actions "
            f"can't reach. Set {CONFIDENT_BASE_URL_SETTING} to a URL CI can "
            "reach (for example a tunnel to your local backend) and run this "
            "again."
        )


def _print_ci_cd_page(link: Optional[str]) -> None:
    if link:
        console.print(f"{INDENT}{_link(link)}", soft_wrap=True)


def _connect_repository(
    context: RepositoryContext, repository_id: int, options: EvalGateOptions
) -> ConnectedRepository:
    repository = context.repository
    with _status(
        f"Connecting {escape(repository.full_name)} to Confident AI..."
    ):
        connected = _register_repository(context, repository_id, options)
    console.print(
        f"{DONE} Connected {escape(repository.full_name)} to Confident AI",
        soft_wrap=True,
    )
    return connected


def _for_multi_turn_dataset(plan: LinkCiPlan) -> LinkCiPlan:
    return replace(
        plan,
        generated_files={
            path: (
                MULTI_TURN_EVAL_GATE_ENTRYPOINT
                if path == EVAL_GATE_ENTRYPOINT_PATH
                else content
            )
            for path, content in plan.generated_files.items()
        },
        pull_request_body=_eval_gate_pull_request_body(
            plan.default_branch, multi_turn=True
        ),
    )


def _print_multi_turn_signature() -> None:
    console.print(
        f"{WARNING} The dataset is multi-turn, so {EVAL_GATE_ENTRYPOINT_PATH} "
        f"needs [bold cyan]{MULTI_TURN_EVAL_GATE_RUN_SIGNATURE}[/] to follow "
        "the conversation. Check yours before the next run.",
        soft_wrap=True,
    )


def _record_pull_request(
    context: RepositoryContext,
    repository_id: int,
    options: EvalGateOptions,
    pull_request_url: Optional[str],
) -> None:
    """Tells Confident AI which pull request adds the gate, so its CI/CD page
    can link it until the first run on the default branch sets a baseline.
    The gate works without it, so a failure here doesn't fail the command."""
    number = (
        _pull_request_number(pull_request_url) if pull_request_url else None
    )
    if number is None:
        return
    try:
        _register_repository(context, repository_id, options, number)
    except LinkCiError:
        pass


def _link_eval_gate(
    cwd: Path, options: EvalGateOptions, yes: bool, branch: str
) -> None:
    _assert_eval_gate_ready(options)
    with _status("Checking your repository..."):
        context = _find_repository(cwd)
    repository = context.repository
    gh = _resolve_gh(repository, yes, required=True)
    with _status(f"Checking {escape(repository.full_name)} on GitHub..."):
        repository_id = _find_repository_id(gh, repository)
        existing_workflow = _find_eval_gate_workflow(context)
        if existing_workflow is None:
            _assert_branch_available(context, branch)

    if existing_workflow:
        connected = _connect_repository(context, repository_id, options)
        console.print(
            f"{DONE} {escape(existing_workflow)} on "
            f"{escape(context.default_branch)} already runs Confident AI's "
            "eval gate, so there's nothing to push. Its settings are on "
            "Confident AI's CI/CD page:",
            soft_wrap=True,
        )
        _print_ci_cd_page(connected.ci_cd_page)
        if connected.multi_turn:
            _print_multi_turn_signature()
        return

    with _status(
        f"Checking {escape(repository.full_name)} with Confident AI..."
    ):
        _assert_repository_linkable(context, repository_id)
    plan = _plan_eval_gate(cwd, context, options)
    _print_plan(plan)
    local_files = _confirm_local_files(plan, yes)
    plan = _choose_secrets(plan, yes)
    secrets = _plan_secrets(gh, plan, yes)
    connected = _connect_repository(context, repository_id, options)
    if connected.multi_turn:
        plan = _for_multi_turn_dataset(plan)
    missing_secrets = _apply_secrets(gh, plan, secrets)
    pull_request_url = _push_and_open_pull_request(
        plan, gh, branch, secrets, local_files
    )
    _record_pull_request(context, repository_id, options, pull_request_url)
    closing = _print_pull_request(
        plan, branch, pull_request_url, missing_secrets
    )
    default_branch = escape(context.default_branch)
    console.print(
        f"{closing}{INDENT}Then every pull request is scored on your dataset "
        f"against the latest run on {default_branch}. The first push to "
        f"{default_branch} sets that baseline.",
        soft_wrap=True,
    )
    if EVAL_GATE_ENTRYPOINT_PATH in plan.generated_files:
        signature = (
            MULTI_TURN_EVAL_GATE_RUN_SIGNATURE
            if connected.multi_turn
            else EVAL_GATE_RUN_SIGNATURE
        )
        console.print(
            f"» Implement [bold cyan]{signature}[/] in "
            f"{EVAL_GATE_ENTRYPOINT_PATH} so it calls your app.",
            soft_wrap=True,
        )
    elif connected.multi_turn:
        _print_multi_turn_signature()
    unset = [
        label
        for label, value in (
            ("a dataset", options.dataset_alias),
            ("an evaluator collection", options.evaluator_collection),
        )
        if not value
    ]
    if unset:
        console.print(
            f"{WARNING} Choose {_join(unset)} for this repository on "
            "Confident AI's CI/CD page, or the gate has nothing to run:",
            soft_wrap=True,
        )
    else:
        console.print(
            "» Change the dataset, evaluator collection or tolerance on "
            "Confident AI's CI/CD page:",
            soft_wrap=True,
        )
    _print_ci_cd_page(connected.ci_cd_page)


def link_ci_command(
    test_file_or_directory: Optional[str] = typer.Argument(
        None,
        help="The tests to run in CI. Defaults to the tests of your last "
        "`deepeval test run` in this directory, with the same options.",
    ),
    dataset: Optional[str] = typer.Option(
        None,
        "--dataset",
        help="Add Confident AI's eval gate instead of `deepeval test run`: "
        f"every pull request runs `{EVAL_GATE_RUN_SIGNATURE}` in "
        f"{EVAL_GATE_ENTRYPOINT_PATH} on this dataset's goldens (its alias), or "
        "simulates a conversation with it for each golden of a multi-turn "
        "dataset. "
        "Needs the GitHub CLI.",
    ),
    dataset_version: Optional[str] = typer.Option(
        None,
        "--dataset-version",
        help="The version of --dataset to gate on. Defaults to the latest.",
    ),
    evaluator_collection: Optional[str] = typer.Option(
        None,
        "--evaluator-collection",
        help="The evaluator collection Confident AI scores each pull request "
        "with. Implies the eval gate, like --dataset. Pass a new one when "
        "switching the repository between single-turn and multi-turn datasets.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Answer yes to every prompt: include uncommitted files and copy "
        "every local API key to the repository secrets with gh. A secret the "
        "repository already has is saved under a new name instead of "
        "overwritten.",
    ),
    branch: str = typer.Option(
        DEFAULT_BRANCH_NAME,
        "--branch",
        help="The branch to open the pull request from.",
    ),
) -> None:
    cwd = Path.cwd()
    options = EvalGateOptions(
        dataset_alias=dataset,
        dataset_version=dataset_version,
        evaluator_collection=evaluator_collection,
    )
    eval_gate = bool(dataset or dataset_version or evaluator_collection)
    try:
        if eval_gate and test_file_or_directory:
            raise LinkCiError(
                "Pass either the tests to run or "
                "--dataset/--evaluator-collection, not both."
            )
        if eval_gate:
            _link_eval_gate(cwd, options, yes, branch)
        else:
            _link_unit_tests(cwd, test_file_or_directory, yes, branch)
    except LinkCiError as e:
        error_console.print(f"❌ {escape(str(e))}", soft_wrap=True)
        raise typer.Exit(code=1)
    except (typer.Abort, AuthFlowError):
        console.print("\nCancelled. Nothing was pushed.")
        raise typer.Exit(code=1)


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
