from time import perf_counter

import pytest

from deepeval.classifiers.classifier.steps.trace import construct_trace_dict
from deepeval.dataset import Golden
from deepeval.constants import PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME
from deepeval.evaluate.configs import DisplayConfig, ErrorConfig
from deepeval.evaluate.execute import trace_scope as trace_scope_mod
from deepeval.evaluate.execute.trace_scope import (
    _assert_test_from_current_trace,
)
from deepeval.metrics import (
    AgentLoopDetectionMetric,
    BaseMetric,
    PatternMatchMetric,
)
from deepeval.metrics.agent_judge.agent_judge import _walk_spans
from deepeval.test_run import global_test_run_manager
from deepeval.tracing import observe
from deepeval.tracing.context import current_trace_context
from deepeval.tracing.tracing import Observer, trace_manager
from deepeval.tracing.types import (
    BaseSpan,
    EvalMode,
    EvalSession,
    Trace,
    TraceSpanStatus,
)
from tests.test_core.stubs import make_span_api_like


class CapturingMetric(BaseMetric):
    def __init__(self, expected_input: str, expected_output: str):
        self.expected_input = expected_input
        self.expected_output = expected_output
        self.threshold = 1.0
        self.score = None
        self.reason = None
        self.success = None
        self.error = None
        self.strict_mode = False
        self.evaluation_model = None
        self.evaluation_cost = None
        self.verbose_logs = None
        self.skipped = False

    @property
    def __name__(self):
        return "CapturingMetric"

    def measure(self, test_case, *args, **kwargs):
        self.test_case = test_case
        self.reason = f"{test_case.input} -> {test_case.actual_output}"
        self.score = float(
            test_case.input == self.expected_input
            and test_case.actual_output == self.expected_output
        )
        self.success = self.score == 1.0
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self):
        return bool(self.success)


def _make_pytest_wrapped_trace(app_span: BaseSpan) -> Trace:
    now = perf_counter()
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
    return Trace(
        uuid="trace",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[wrapper],
        start_time=now,
        end_time=None,
    )


def test_assert_test_metrics_run_at_trace_level_with_golden_input(
    monkeypatch,
):
    app_span = BaseSpan(
        uuid="app",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace",
        parent_uuid="wrapper",
        start_time=perf_counter(),
        end_time=perf_counter(),
        name="llm_app",
        input={"query": "ignored for trace metrics"},
        output="trace answer",
    )
    trace = _make_pytest_wrapped_trace(app_span)

    monkeypatch.setattr(
        trace_scope_mod.trace_manager,
        "_convert_span_to_api_span",
        lambda *_: make_span_api_like(),
        raising=True,
    )
    monkeypatch.setattr(
        trace_scope_mod.global_test_run_manager,
        "update_test_run",
        lambda *_a, **_k: None,
        raising=True,
    )
    monkeypatch.setattr(
        trace_scope_mod.global_test_run_manager,
        "save_test_run",
        lambda *_a, **_k: None,
        raising=True,
    )

    token = current_trace_context.set(trace)
    try:
        result = _assert_test_from_current_trace(
            golden=Golden(input="golden question"),
            metrics=[CapturingMetric("golden question", "trace answer")],
            error_config=ErrorConfig(ignore_errors=False),
            display_config=DisplayConfig(
                show_indicator=False, verbose_mode=False
            ),
        )
    finally:
        current_trace_context.reset(token)

    assert result.input == "golden question"
    assert result.actual_output == "trace answer"
    assert result.metrics_data[0].success is True


def test_assert_test_uses_observe_metrics_for_span_level_evals(monkeypatch):
    app_span = BaseSpan(
        uuid="app",
        status=TraceSpanStatus.SUCCESS,
        children=[],
        trace_uuid="trace",
        parent_uuid="wrapper",
        start_time=perf_counter(),
        end_time=perf_counter(),
        name="retriever",
        input="span question",
        output="span answer",
        metrics=[CapturingMetric("span question", "span answer")],
    )
    trace = _make_pytest_wrapped_trace(app_span)
    captured = {}

    monkeypatch.setattr(
        trace_scope_mod.trace_manager,
        "_convert_span_to_api_span",
        lambda *_: make_span_api_like(),
        raising=True,
    )

    def capture_test_run(api_test_case, *_args, **_kwargs):
        captured["api_test_case"] = api_test_case

    monkeypatch.setattr(
        trace_scope_mod.global_test_run_manager,
        "update_test_run",
        capture_test_run,
        raising=True,
    )
    monkeypatch.setattr(
        trace_scope_mod.global_test_run_manager,
        "save_test_run",
        lambda *_a, **_k: None,
        raising=True,
    )

    token = current_trace_context.set(trace)
    try:
        result = _assert_test_from_current_trace(
            golden=Golden(input="golden question"),
            error_config=ErrorConfig(ignore_errors=False),
            display_config=DisplayConfig(
                show_indicator=False, verbose_mode=False
            ),
        )
    finally:
        current_trace_context.reset(token)

    api_test_case = captured["api_test_case"]
    assert result.success is True
    assert result.metrics_data == []
    assert api_test_case.trace.base_spans[0].metrics_data[0].success is True


@pytest.fixture
def observed_test():
    previous_session = trace_manager.eval_session
    trace_manager.eval_session = EvalSession(mode=EvalMode.EVALUATE)
    global_test_run_manager.reset()
    try:
        with Observer("custom", func_name=PYTEST_TRACE_TEST_WRAPPER_SPAN_NAME):
            yield
    finally:
        trace_manager.eval_session = previous_session
        global_test_run_manager.reset()


def test_assert_test_scores_each_observed_call(observed_test):
    @observe(type="tool", metrics=[PatternMatchMetric(pattern=r"\d+")])
    def normalize_id(value):
        return value.strip()

    normalize_id(" 457 ")
    normalize_id(" #457 ")
    result = _assert_test_from_current_trace(
        golden=Golden(input="Normalize IDs")
    )

    assert result.success is False
    trace = global_test_run_manager.get_test_run().test_cases[-1].trace
    assert [s.metrics_data[0].score for s in trace.tool_spans] == [1, 0]
    assert all(s.parent_uuid is None for s in trace.tool_spans)


def test_trace_metric_sees_repeated_sibling_tools(observed_test):
    @observe(type="tool")
    def count_words(text):
        return len(text.split())

    count_words("DeepEval")
    count_words("DeepEval")
    metric = AgentLoopDetectionMetric(repetition_threshold=2, strict_mode=True)
    result = _assert_test_from_current_trace(
        golden=Golden(input="Count words"), metrics=[metric]
    )

    assert metric.score_breakdown["tool_repetition"] == 0.5
    assert result.success is False


@pytest.mark.parametrize("with_sibling", [False, True])
def test_trace_readers_keep_real_roots_and_depths(observed_test, with_sibling):
    @observe(type="tool")
    def normalize_id(value):
        return value.strip()

    @observe(type="agent")
    def normalize(value):
        return normalize_id(value)

    normalize(" 457 ")
    if with_sibling:
        normalize_id(" 463 ")

    metric = CapturingMetric("Normalize IDs", "457")
    metric.requires_trace = True
    result = _assert_test_from_current_trace(
        golden=Golden(input="Normalize IDs"), metrics=[metric]
    )
    assert result.success
    case = metric.test_case
    trace = case._trace_dict
    expected = [("0", 0, "normalize"), ("0.0", 1, "normalize_id")]
    if with_sibling:
        assert [span["output"] for span in trace["children"]] == ["457", "463"]
        expected.append(("1", 0, "normalize_id"))
    else:
        assert trace["name"] == "normalize"

    assert [
        (key, depth, span.get("name"))
        for key, depth, span in _walk_spans(trace)
    ] == expected
    spans = construct_trace_dict(case)["spans"]
    assert [(s["index"], s["name"]) for s in spans] == [
        (i, name) for i, (_, _, name) in enumerate(expected, start=1)
    ]
