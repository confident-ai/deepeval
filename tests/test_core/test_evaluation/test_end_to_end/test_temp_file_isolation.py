"""Standalone evaluate() runs must not share `deepeval test run`'s temp file.

Two runs in one working directory (two scripts, or `pytest -n 2` with an
evaluate() per test) used to append to, and then delete, each other's
`.deepeval/.temp_test_run_data.json`, so each printed, saved and uploaded a
test run holding the other run's test cases.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest

import deepeval
from deepeval.constants import PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME
from deepeval.dataset import Golden
from deepeval.evaluate import assert_test, evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.evaluate.execute import trace_scope as trace_scope_mod
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run import global_test_run_manager
from deepeval.test_run.api import LLMApiTestCase
from deepeval.test_run.test_run import TEMP_FILE_PATH, TestRun, TestRunManager
from deepeval.tracing.api import MetricData
from deepeval.tracing.context import current_trace_context
from deepeval.tracing.types import BaseSpan, Trace, TraceSpanStatus
from tests.test_core.stubs import make_span_api_like

_QUIET_DISPLAY = DisplayConfig(show_indicator=False, print_results=False)
_PEER_CASE = "peer-case"
_CHILD_TIMEOUT_S = 120
_REPO_ROOT = Path(deepeval.__file__).resolve().parents[1]

# One evaluate() run with two test cases. The metric holds each case until
# the peer process reaches the same case, so both runs have created their
# test run before either records a case, and both have recorded their first
# case before either records its second.
_LOCKSTEP_RUN = """
import sys
import time
from pathlib import Path

from deepeval.evaluate import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

run_name, peer_name, results_folder = sys.argv[1:4]
BARRIER_TIMEOUT_S = 60
BARRIER_POLL_S = 0.05


def wait_for_peer(step):
    Path(f"{run_name}.{step}.reached").touch()
    deadline = time.monotonic() + BARRIER_TIMEOUT_S
    while not Path(f"{peer_name}.{step}.reached").exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{peer_name} never reached case {step}")
        time.sleep(BARRIER_POLL_S)


class LockstepMetric(BaseMetric):
    def __init__(self):
        self.threshold = 0.5
        self.strict_mode = False
        self.async_mode = False

    @property
    def __name__(self):
        return "Lockstep"

    def measure(self, test_case, *args, **kwargs):
        wait_for_peer(test_case.input.rsplit("-", 1)[1])
        self.score = 1.0
        self.success = True
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.success


evaluate(
    test_cases=[
        LLMTestCase(input=f"{run_name}-{step}", actual_output="ok")
        for step in range(2)
    ],
    metrics=[LockstepMetric()],
    async_config=AsyncConfig(run_async=False),
    display_config=DisplayConfig(
        show_indicator=False,
        print_results=False,
        results_folder=results_folder,
    ),
)
"""


class _PassMetric(BaseMetric):
    """Always passes. Optionally runs a callback the first time it measures."""

    def __init__(self, on_first_measure=None):
        self.threshold = 0.5
        self.strict_mode = False
        self.on_first_measure = on_first_measure

    @property
    def __name__(self):
        return "Pass"

    def measure(self, test_case, *args, **kwargs):
        if self.on_first_measure is not None:
            on_first_measure, self.on_first_measure = (
                self.on_first_measure,
                None,
            )
            on_first_measure()
        self.score = 1.0
        self.success = True
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.success


def _write_peer_run():
    """What a run already using the shared temp file has written to it."""
    peer = TestRunManager()
    peer.save_to_disk = True
    peer.create_test_run()
    peer.update_test_run(
        LLMApiTestCase(
            name=_PEER_CASE,
            input=_PEER_CASE,
            actualOutput="ok",
            order=0,
            success=True,
            metricsData=[
                MetricData(name="Pass", threshold=0.5, success=True, score=1)
            ],
        ),
        LLMTestCase(input=_PEER_CASE, actual_output="ok"),
    )


def _cases_in_shared_temp_file():
    with open(TEMP_FILE_PATH) as file:
        return [case.input for case in TestRun.load(file).test_cases]


def _make_cases(label: str):
    return [
        LLMTestCase(input=f"{label}-{i}", actual_output="ok") for i in range(2)
    ]


@pytest.fixture(autouse=True)
def _reset_test_run_manager():
    global_test_run_manager.reset()
    yield
    global_test_run_manager.reset()


def test_concurrent_evaluate_processes_keep_their_own_test_cases(
    tmp_path: Path,
):
    script = tmp_path / "lockstep_run.py"
    script.write_text(_LOCKSTEP_RUN)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_REPO_ROOT), env.get("PYTHONPATH")])
    )
    runs = {}
    try:
        for run_name, peer_name in (("A", "B"), ("B", "A")):
            runs[run_name] = subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    run_name,
                    peer_name,
                    str(tmp_path / f"results-{run_name}"),
                ],
                cwd=tmp_path,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        for run in runs.values():
            output, _ = run.communicate(timeout=_CHILD_TIMEOUT_S)
            assert run.returncode == 0, output
    finally:
        for run in runs.values():
            if run.poll() is None:
                run.kill()
                run.communicate()

    for run_name in runs:
        (saved_run,) = (tmp_path / f"results-{run_name}").glob(
            "test_run_*.json"
        )
        saved_cases = json.loads(saved_run.read_text())["testCases"]
        assert sorted(case["input"] for case in saved_cases) == [
            f"{run_name}-0",
            f"{run_name}-1",
        ]


@pytest.mark.parametrize("run_async", [False, True])
def test_evaluate_leaves_a_run_in_the_shared_temp_file_alone(run_async):
    evaluate(
        test_cases=_make_cases("own"),
        metrics=[_PassMetric(on_first_measure=_write_peer_run)],
        async_config=AsyncConfig(run_async=run_async),
        display_config=_QUIET_DISPLAY,
    )

    test_run = global_test_run_manager.test_run
    assert sorted(case.input for case in test_run.test_cases) == [
        "own-0",
        "own-1",
    ]
    assert test_run.test_passed == 2
    assert _cases_in_shared_temp_file() == [_PEER_CASE]


def test_trace_scoped_assert_test_after_evaluate_leaves_the_shared_temp_file_alone(
    monkeypatch,
):
    evaluate(
        test_cases=_make_cases("own"),
        metrics=[_PassMetric()],
        async_config=AsyncConfig(run_async=False),
        display_config=_QUIET_DISPLAY,
    )
    _write_peer_run()
    peer_run = Path(TEMP_FILE_PATH).read_bytes()

    monkeypatch.setattr(
        trace_scope_mod.trace_manager,
        "_convert_span_to_api_span",
        lambda *_: make_span_api_like(),
        raising=True,
    )
    now = perf_counter()
    app_span = BaseSpan(
        uuid="app",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace",
        parent_uuid="wrapper",
        start_time=now,
        end_time=now,
        name="llm_app",
        output="trace answer",
    )
    wrapper_span = BaseSpan(
        uuid="wrapper",
        status=TraceSpanStatus.SUCCESS,
        children=[app_span],
        trace_uuid="trace",
        parent_uuid=None,
        start_time=now,
        end_time=now,
        name=PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME,
    )
    trace = Trace(
        uuid="trace",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[wrapper_span],
        start_time=now,
        end_time=None,
    )
    token = current_trace_context.set(trace)
    try:
        assert_test(golden=Golden(input="traced"), metrics=[_PassMetric()])
    finally:
        current_trace_context.reset(token)

    assert Path(TEMP_FILE_PATH).read_bytes() == peer_run


def test_deepeval_test_run_still_shares_one_temp_file(monkeypatch):
    # `deepeval test run` and its pytest-xdist workers hand the run over
    # through the shared temp file, so it must stay the one in use there.
    monkeypatch.setenv("DEEPEVAL", "1")
    global_test_run_manager.reset()
    global_test_run_manager.save_to_disk = True
    global_test_run_manager.create_test_run()

    evaluate(
        test_cases=_make_cases("cli"),
        metrics=[_PassMetric()],
        async_config=AsyncConfig(run_async=False),
        display_config=_QUIET_DISPLAY,
    )

    assert global_test_run_manager.temp_file_path == TEMP_FILE_PATH
    assert _cases_in_shared_temp_file() == ["cli-0", "cli-1"]
    temp_file = Path(TEMP_FILE_PATH)
    assert list(temp_file.parent.glob(".temp_test_run_data*.json")) == [
        temp_file
    ]
