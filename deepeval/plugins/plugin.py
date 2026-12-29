import pytest
import os
import uuid
from contextlib import AbstractContextManager
from rich import print
from rich.markup import escape
from typing import Optional, Any
from deepeval.constants import (
    PYTEST_RUN_TEST_NAME,
    PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME,
)
from deepeval.telemetry import (
    TELEMETRY_RUN_ID_ENV_VAR,
    Entrypoint,
    capture_evaluation_run,
)
from deepeval.test_run import global_test_run_manager
from deepeval.test_run.stream import TEST_RUN_STREAM_ID_ENV_VAR
from deepeval.utils import get_is_running_deepeval


def pytest_addoption(parser):
    parser.addoption(
        "--identifier",
        action="store",
        default=None,
        help="Custom identifier for the test run",
    )


def pytest_configure(config: pytest.Config) -> None:
    # Set before xdist spawns its workers, which happens at session start, so
    # every worker process inherits the id through the environment and the
    # whole `-n` session reports as one run.
    os.environ.setdefault(TELEMETRY_RUN_ID_ENV_VAR, str(uuid.uuid4()))


def _is_xdist_worker(config: pytest.Config) -> bool:
    return hasattr(config, "workerinput")


def _telemetry_belongs_here(config: pytest.Config) -> bool:
    """Whether this process should account for the session.

    Under `-n` the controller runs no tests, so counting it would add an empty
    run alongside the workers that did the work.
    """
    if _is_xdist_worker(config):
        return True
    return getattr(config.option, "dist", "no") in (None, "no")


_run_scope: Optional[AbstractContextManager] = None


def pytest_sessionstart(session: pytest.Session):
    is_running_deepeval = get_is_running_deepeval()
    identifier = session.config.getoption("identifier", None)

    if is_running_deepeval:
        global_test_run_manager.save_to_disk = True
        global_test_run_manager.create_test_run(
            identifier=identifier,
            file_name=session.config.getoption("file_or_dir")[0],
        )
        # `deepeval test run` streams the run from its own process; workers
        # send their test cases to that same run.
        streamed_test_run_id = os.environ.get(TEST_RUN_STREAM_ID_ENV_VAR)
        if streamed_test_run_id and _is_xdist_worker(session.config):
            global_test_run_manager.attach_stream(streamed_test_run_id)

    # The scope lives here rather than in `deepeval test run` because this is
    # the process the tests actually run in. `skip_if_empty` keeps unrelated
    # pytest suites silent: the plugin auto-loads wherever deepeval is
    # installed, and a session with no deepeval assertions is not an
    # evaluation.
    global _run_scope
    if _run_scope is None and _telemetry_belongs_here(session.config):
        _run_scope = capture_evaluation_run(
            Entrypoint.PYTEST,
            run_id=os.environ.get(TELEMETRY_RUN_ID_ENV_VAR),
            skip_if_empty=True,
        )
        _run_scope.__enter__()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(
    item: pytest.Item, nextitem: Optional[pytest.Item]
) -> Optional[Any]:
    os.environ[PYTEST_RUN_TEST_NAME] = item.nodeid.split("::")[-1]
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Wrap each test in a deepeval evaluation scope so `@observe` spans, and
    calls to any library confident-trace supports, get attached to the
    in-flight test run via `assert_test(golden=..., metrics=...)`.
    """
    if not get_is_running_deepeval():
        yield
        return

    from deepeval.tracing.otel.setup import start_automatic_tracing
    from deepeval.tracing.tracing import Observer, trace_manager
    from deepeval.tracing.types import EvalMode, EvalSession

    prev_session = trace_manager.eval_session
    trace_manager.eval_session = EvalSession(mode=EvalMode.EVALUATE)
    # Here rather than at session start: the test's fixtures have run, so an
    # OpenTelemetry setup of the user's own is already in place to reuse.
    stop_automatic_tracing = start_automatic_tracing()
    observer = Observer("custom", func_name=PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME)
    observer.__enter__()
    try:
        yield
    finally:
        try:
            observer.__exit__(None, None, None)
        finally:
            stop_automatic_tracing()
            trace_manager.eval_session = prev_session


def pytest_keyboard_interrupt(excinfo):
    global_test_run_manager.interrupted = True


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus):
    print("Running teardown with pytest sessionfinish...")

    yield

    if _is_xdist_worker(session.config):
        global_test_run_manager.close_stream()

    global _run_scope
    if _run_scope is not None:
        scope, _run_scope = _run_scope, None
        # A failing assertion is a normal evaluation result, not a failed run,
        # so the exit status is deliberately not turned into an outcome.
        scope.__exit__(None, None, None)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    for report in terminalreporter.getreports("skipped"):
        if report.skipped:
            # pytest stores a skip as a (path, lineno, "Skipped: <reason>")
            # tuple, and `longreprtext` is that tuple's repr.
            if isinstance(report.longrepr, tuple):
                reason = report.longrepr[2].removeprefix("Skipped: ")
            else:
                reason = report.longreprtext.split("\n")[-1]
            # Node ids and reasons are user text. Unescaped, Rich drops
            # "[golden0]" as a style tag and raises on "[/INST]".
            print(
                f"Test {escape(report.nodeid)} was skipped. "
                f"Reason: {escape(reason)}"
            )
