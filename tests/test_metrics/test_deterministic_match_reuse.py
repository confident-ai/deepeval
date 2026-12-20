import pytest

from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import ExactMatchMetric, PatternMatchMetric
from deepeval.test_case import LLMTestCase


class TestExactMatchMetricReuse:
    def test_invalid_case_clears_previous_result(self):
        metric = ExactMatchMetric(verbose_mode=True)
        valid = LLMTestCase(
            input="q",
            actual_output="hello",
            expected_output="hello",
        )
        assert metric.measure(valid, _show_indicator=False) == 1.0
        assert metric.success is True
        assert metric.verbose_logs is not None

        missing = LLMTestCase(input="q", actual_output="hello")
        with pytest.raises(MissingTestCaseParamsError, match="expected_output"):
            metric.measure(missing, _show_indicator=False)

        assert metric.error is not None
        assert "expected_output" in metric.error
        assert metric.score is None
        assert metric.success is None
        assert metric.reason is None
        assert metric.precision is None
        assert metric.recall is None
        assert metric.f1 is None
        assert metric.verbose_logs is None

    @pytest.mark.asyncio
    async def test_reuse_after_missing_expected_output(self):
        metric = ExactMatchMetric()
        with pytest.raises(MissingTestCaseParamsError, match="expected_output"):
            metric.measure(
                LLMTestCase(input="q", actual_output="hello"),
                _show_indicator=False,
            )

        score = await metric.a_measure(
            LLMTestCase(
                input="q", actual_output="hello", expected_output="hello"
            ),
            _show_indicator=False,
        )
        assert score == 1.0
        assert metric.success is True
        assert metric.error is None


class TestPatternMatchMetricReuse:
    def test_invalid_case_clears_previous_result(self):
        metric = PatternMatchMetric(pattern=r"^ok$", verbose_mode=True)
        valid = LLMTestCase(input="q", actual_output="ok")
        assert metric.measure(valid, _show_indicator=False) == 1.0
        assert metric.success is True
        assert metric.verbose_logs is not None

        missing = LLMTestCase(input="q")
        with pytest.raises(MissingTestCaseParamsError, match="actual_output"):
            metric.measure(missing, _show_indicator=False)

        assert metric.error is not None
        assert "actual_output" in metric.error
        assert metric.score is None
        assert metric.success is None
        assert metric.reason is None
        assert metric.verbose_logs is None

    @pytest.mark.asyncio
    async def test_reuse_after_missing_actual_output(self):
        metric = PatternMatchMetric(pattern=r"^ok$")
        with pytest.raises(MissingTestCaseParamsError, match="actual_output"):
            metric.measure(LLMTestCase(input="q"), _show_indicator=False)

        score = await metric.a_measure(
            LLMTestCase(input="q", actual_output="ok"),
            _show_indicator=False,
        )
        assert score == 1.0
        assert metric.success is True
        assert metric.error is None
