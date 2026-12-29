"""A test case whose every metric was skipped (``skip_on_missing_params``)
has no verdict: ``success`` is ``None``, not passed and not failed. A case
with at least one real metric result keeps its usual verdict."""

import pytest

from deepeval.errors import MissingTestCaseParamsError
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.evaluate.evaluate import evaluate
from deepeval.metrics import BaseConversationalMetric, BaseMetric
from deepeval.test_case import ConversationalTestCase, LLMTestCase, Turn


class _OfflineMetric:
    """Skips when ``needs`` is missing on the test case; otherwise passes
    when that field contains the word "pass". Never calls a model."""

    def __init__(self, needs: str):
        self.needs = needs
        self.threshold = 0.5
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
        return f"Needs {self.needs}"

    def measure(self, test_case, *args, **kwargs):
        value = getattr(test_case, self.needs)
        if value is None:
            raise MissingTestCaseParamsError(f"missing {self.needs}")
        self.score = 1.0 if "pass" in str(value) else 0.0
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self):
        return bool(self.success)


class OfflineMetric(_OfflineMetric, BaseMetric):
    pass


class OfflineConversationalMetric(_OfflineMetric, BaseConversationalMetric):
    pass


def _llm_case(name, expected_output, context):
    return LLMTestCase(
        name=name,
        input="q",
        actual_output="a",
        expected_output=expected_output,
        context=context,
    )


def _conversational_case(name, scenario, context):
    return ConversationalTestCase(
        name=name,
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content="hello"),
        ],
        scenario=scenario,
        context=context,
    )


def _run(kind, run_async):
    if kind == "llm":
        make, first = _llm_case, "expected_output"
        metric_cls = OfflineMetric
    else:
        make, first = _conversational_case, "scenario"
        metric_cls = OfflineConversationalMetric
    cases = [
        make("all_skipped", None, None),
        make("some_skipped_pass", None, ["pass"]),
        make("some_skipped_fail", None, ["fail"]),
        make("none_skipped", "pass", ["pass"]),
    ]
    result = evaluate(
        cases,
        [metric_cls(first), metric_cls("context")],
        error_config=ErrorConfig(skip_on_missing_params=True),
        display_config=DisplayConfig(
            print_results=False, show_indicator=False, inspect_after_run=False
        ),
        async_config=AsyncConfig(run_async=run_async),
    )
    return {r.name: r for r in result.test_results}


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["llm", "conversational"])
def test_all_skipped_case_has_no_verdict(kind, run_async):
    results = _run(kind, run_async)

    assert results["all_skipped"].success is None
    assert not results["all_skipped"].metrics_data


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["llm", "conversational"])
def test_cases_with_a_real_result_keep_their_verdict(kind, run_async):
    results = _run(kind, run_async)

    assert results["some_skipped_pass"].success is True
    assert len(results["some_skipped_pass"].metrics_data) == 1
    assert results["some_skipped_fail"].success is False
    assert len(results["some_skipped_fail"].metrics_data) == 1
    assert results["none_skipped"].success is True
    assert len(results["none_skipped"].metrics_data) == 2
