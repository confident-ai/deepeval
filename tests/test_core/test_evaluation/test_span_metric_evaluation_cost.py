"""The cost of a metric on an @observe span counts toward its test case and
the test run, the same as the cost of a metric on the trace."""

from time import perf_counter

import pytest

from deepeval.constants import PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate.configs import (
    AsyncConfig,
    CacheConfig,
    DisplayConfig,
    ErrorConfig,
)
from deepeval.evaluate.execute import trace_scope as trace_scope_mod
from deepeval.evaluate.execute.trace_scope import (
    _assert_test_from_current_trace,
)
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run import global_test_run_manager
from deepeval.tracing import observe, update_current_span
from deepeval.tracing.context import current_trace_context
from deepeval.tracing.types import BaseSpan, Trace, TraceSpanStatus
from tests.test_core.stubs import make_span_api_like

COST = 0.25


class CostlyMetric(BaseMetric):
    """Passes every test case and reports a fixed evaluation cost, as a
    judge metric does after its LLM calls."""

    def __init__(self):
        self.threshold = 0.5
        self.async_mode = False

    @property
    def __name__(self):
        return "Costly"

    def measure(self, test_case, *args, **kwargs):
        self.evaluation_cost = COST
        self.score = 1.0
        self.success = True
        self.reason = "ok"
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return bool(self.success)


@pytest.fixture
def captured_test_run(monkeypatch):
    captured = {}

    def wrap_up_test_run(*args, **kwargs):
        captured["test_run"] = global_test_run_manager.get_test_run()
        return None, None

    global_test_run_manager.reset()
    monkeypatch.setattr(
        global_test_run_manager, "wrap_up_test_run", wrap_up_test_run
    )
    yield captured
    global_test_run_manager.reset()


@pytest.mark.parametrize("run_async", [False, True])
def test_span_metric_cost_counts_toward_test_run(captured_test_run, run_async):
    @observe(metrics=[CostlyMetric()])
    def generate(query: str) -> str:
        update_current_span(
            test_case=LLMTestCase(input=query, actual_output="Paris")
        )
        return "Paris"

    @observe()
    def app(query: str) -> str:
        return generate(query)

    dataset = EvaluationDataset(
        goldens=[Golden(input="France?"), Golden(input="Spain?")]
    )
    for golden in dataset.evals_iterator(
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
        cache_config=CacheConfig(use_cache=False, write_cache=False),
    ):
        app(golden.input)

    test_run = captured_test_run["test_run"]
    assert [t.evaluation_cost for t in test_run.test_cases] == [COST, COST]
    assert test_run.evaluation_cost == pytest.approx(2 * COST)


def test_assert_test_span_metric_cost_counts_toward_test_case(monkeypatch):
    now = perf_counter()
    app_span = BaseSpan(
        uuid="app",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace",
        parent_uuid="wrapper",
        start_time=now,
        end_time=now,
        name="generate",
        input="France?",
        output="Paris",
        metrics=[CostlyMetric()],
    )
    wrapper = BaseSpan(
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
        root_spans=[wrapper],
        start_time=now,
        end_time=None,
    )
    captured = {}

    monkeypatch.setattr(
        trace_scope_mod.trace_manager,
        "_convert_span_to_api_span",
        lambda *_: make_span_api_like(),
    )
    monkeypatch.setattr(
        trace_scope_mod.global_test_run_manager,
        "update_test_run",
        lambda api_test_case, *_a, **_k: captured.update(
            api_test_case=api_test_case
        ),
    )
    monkeypatch.setattr(
        trace_scope_mod.global_test_run_manager,
        "save_test_run",
        lambda *_a, **_k: None,
    )

    token = current_trace_context.set(trace)
    try:
        _assert_test_from_current_trace(
            golden=Golden(input="France?"),
            error_config=ErrorConfig(ignore_errors=False),
            display_config=DisplayConfig(
                show_indicator=False, verbose_mode=False
            ),
        )
    finally:
        current_trace_context.reset(token)

    assert captured["api_test_case"].evaluation_cost == COST
