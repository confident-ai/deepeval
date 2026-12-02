"""Builds the GitHub Actions workflow `deepeval link-ci` adds to a repository."""

import json
import re
import shlex
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

WORKFLOW_PATH = ".github/workflows/deepeval.yml"
EVAL_GATE_WORKFLOW_PATH = ".github/workflows/confident-eval-gate.yml"
EVAL_GATE_ENTRYPOINT_PATH = "confident_eval.py"
EVAL_GATE_ACTION = "confident-ai/confident-actions/actions/eval-gate@v1"
EVAL_GATE_CHECK_NAME = "Confident PR Eval Gate"

EVAL_GATE_ENTRYPOINT = """# Keep this file at the repository root and keep the function named `run` \u2014
# Confident's runner imports it as `from confident_eval import run`.
def run(input):
    \"\"\"Return your LLM app's output for a single input, as a string.

    Confident calls this once for every item it gates each PR on \u2014 the goldens
    in your pinned dataset and/or the adversarial attacks in your frozen attack suite \u2014
    scores the outputs, and gates the PR on regressions vs. your base branch.

    - `input` is one dataset input or one attack prompt (always a string for attacks);
      run() must take exactly this one argument.
    - Return your app's output as a string. Returning None (or not returning)
      is scored against the text "None", not a real answer.
    \"\"\"
    # TODO: call your application and return its output as a string
    raise NotImplementedError("Implement run() to call your app")
"""


class PackageManager(Enum):
    UV = "uv"
    POETRY = "poetry"
    PIP_REQUIREMENTS = "pip-requirements"
    PIP = "pip"


@dataclass(frozen=True)
class WorkflowConfig:
    default_branch: str
    python_version: str
    package_manager: PackageManager
    test_run_args: List[str]
    secret_sources: Dict[str, str]
    working_directory: str = ""
    env: Dict[str, str] = field(default_factory=dict)
    requirements_mention_deepeval: bool = False


def detect_package_manager(directory: Path) -> PackageManager:
    if (directory / "uv.lock").is_file():
        return PackageManager.UV
    if (directory / "poetry.lock").is_file():
        return PackageManager.POETRY
    if (directory / "requirements.txt").is_file():
        return PackageManager.PIP_REQUIREMENTS
    return PackageManager.PIP


def requirements_mention_deepeval(directory: Path) -> bool:
    try:
        text = (directory / "requirements.txt").read_text(encoding="utf-8")
    except OSError:
        return False
    return re.search(r"^\s*deepeval\b", text, re.MULTILINE) is not None


def detect_python_version(directory: Path, repository_root: Path) -> str:
    for candidate in (directory, repository_root):
        try:
            version = (candidate / ".python-version").read_text().strip()
        except OSError:
            continue
        if re.fullmatch(r"\d+\.\d+(\.\d+)?", version):
            return version
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _install_steps(config: WorkflowConfig) -> List[str]:
    manager = config.package_manager
    if manager is PackageManager.UV:
        return [
            "      - uses: astral-sh/setup-uv@v5",
            "      - name: Install dependencies",
            "        run: uv sync",
        ]
    if manager is PackageManager.POETRY:
        return [
            "      - name: Install dependencies",
            "        run: |",
            "          pipx install poetry",
            "          poetry install",
        ]
    if manager is PackageManager.PIP_REQUIREMENTS:
        install = "pip install -r requirements.txt"
        if not config.requirements_mention_deepeval:
            install += " deepeval"
        return ["      - name: Install dependencies", f"        run: {install}"]
    return [
        "      - name: Install dependencies",
        "        run: pip install deepeval",
    ]


def _run_prefix(manager: PackageManager) -> str:
    if manager is PackageManager.UV:
        return "uv run "
    if manager is PackageManager.POETRY:
        return "poetry run "
    return ""


def _secret_env_lines(secret_sources: Dict[str, str]) -> List[str]:
    return [
        f"      {name}: ${{{{ secrets.{source} }}}}"
        for name, source in secret_sources.items()
    ]


def build_workflow(config: WorkflowConfig) -> str:
    env_lines = _secret_env_lines(config.secret_sources) + [
        f"      {name}: {json.dumps(value)}"
        for name, value in sorted(config.env.items())
    ]
    lines = [
        "name: DeepEval",
        "",
        "on:",
        "  pull_request:",
        "  push:",
        f"    branches: [{json.dumps(config.default_branch)}]",
        "",
        "permissions:",
        "  contents: read",
        "",
        "jobs:",
        "  deepeval:",
        "    name: deepeval test run",
        "    runs-on: ubuntu-latest",
    ]
    if env_lines:
        lines += ["    env:", *env_lines]
    if config.working_directory:
        lines += [
            "    defaults:",
            "      run:",
            f"        working-directory: {json.dumps(config.working_directory)}",
        ]
    lines += [
        "    steps:",
        "      - uses: actions/checkout@v4",
        "      - uses: actions/setup-python@v5",
        "        with:",
        f"          python-version: {json.dumps(config.python_version)}",
        *_install_steps(config),
        "      - name: Run deepeval tests",
        "        run: |",
        "          "
        + _run_prefix(config.package_manager)
        + shlex.join(["deepeval", "test", "run", *config.test_run_args]),
    ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class EvalGateWorkflowConfig:
    default_branch: str
    python_version: str
    package_manager: PackageManager
    base_url: str
    api_key_secret: str
    secret_sources: Dict[str, str]
    working_directory: str = ""
    env: Dict[str, str] = field(default_factory=dict)
    dataset_alias: Optional[str] = None
    dataset_version: Optional[str] = None


def _eval_gate_install_steps(config: EvalGateWorkflowConfig) -> List[str]:
    manager = config.package_manager
    working_directory = (
        [f"        working-directory: {json.dumps(config.working_directory)}"]
        if config.working_directory
        else []
    )
    if manager is PackageManager.UV:
        return [
            "      - uses: astral-sh/setup-uv@v5",
            "      - name: Install dependencies",
            *working_directory,
            "        run: |",
            "          uv sync",
            '          echo "$PWD/.venv/bin" >> "$GITHUB_PATH"',
        ]
    if manager is PackageManager.POETRY:
        return [
            "      - name: Install dependencies",
            *working_directory,
            "        run: |",
            "          pipx install poetry",
            "          poetry config virtualenvs.in-project true",
            "          poetry install",
            '          echo "$PWD/.venv/bin" >> "$GITHUB_PATH"',
        ]
    if manager is PackageManager.PIP_REQUIREMENTS:
        return [
            "      - name: Install dependencies",
            *working_directory,
            "        run: pip install -r requirements.txt",
        ]
    return [
        "      # Install your app's dependencies here, so `run()` in",
        "      # confident_eval.py can import your app.",
    ]


def build_eval_gate_workflow(config: EvalGateWorkflowConfig) -> str:
    env_lines = _secret_env_lines(config.secret_sources) + [
        f"      {name}: {json.dumps(value)}"
        for name, value in sorted(config.env.items())
    ]
    action_inputs = [f"          base_url: {json.dumps(config.base_url)}"]
    if config.dataset_alias:
        action_inputs += [
            f"          dataset_alias: {json.dumps(config.dataset_alias)}",
            "          dataset_version: "
            + json.dumps(config.dataset_version or "latest"),
        ]
    action_inputs.append(
        f"          confident_api_key: ${{{{ secrets.{config.api_key_secret} }}}}"
    )
    lines = [
        f"name: {EVAL_GATE_CHECK_NAME}",
        "",
        "on:",
        "  pull_request:",
        "  push:",
        f"    branches: [{json.dumps(config.default_branch)}]",
        "",
        "permissions:",
        "  contents: read",
        "",
        "jobs:",
        "  eval-gate:",
        "    runs-on: ubuntu-latest",
    ]
    if env_lines:
        lines += ["    env:", *env_lines]
    lines += [
        "    steps:",
        "      - uses: actions/checkout@v4",
        "      - uses: actions/setup-python@v5",
        "        with:",
        f"          python-version: {json.dumps(config.python_version)}",
        *_eval_gate_install_steps(config),
        f"      - name: {EVAL_GATE_CHECK_NAME}",
        f"        uses: {EVAL_GATE_ACTION}",
        "        with:",
        *action_inputs,
    ]
    return "\n".join(lines) + "\n"
