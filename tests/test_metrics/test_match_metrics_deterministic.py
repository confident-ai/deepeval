"""ExactMatchMetric and PatternMatchMetric make no model call, so these run
without an API key. Each passing case has a failing counterpart, so a metric
that always returned 1 would not get through this file."""

import pytest

from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import ExactMatchMetric, PatternMatchMetric
from deepeval.test_case import LLMTestCase

sync_and_async = pytest.mark.parametrize(
    "is_async", [False, True], ids=["sync", "async"]
)


def make_test_case(actual_output, expected_output=None):
    return LLMTestCase(
        input="What is the order ID?",
        actual_output=actual_output,
        expected_output=expected_output,
    )


async def measure(metric, test_case, is_async):
    if is_async:
        return await metric.a_measure(test_case, _show_indicator=False)
    return metric.measure(test_case, _show_indicator=False)


class TestExactMatchMetric:
    @sync_and_async
    @pytest.mark.asyncio
    async def test_identical_outputs_pass(self, is_async):
        metric = ExactMatchMetric()
        test_case = make_test_case("ORD-1042", "ORD-1042")

        assert await measure(metric, test_case, is_async) == 1.0
        assert metric.success is True

    @sync_and_async
    @pytest.mark.asyncio
    async def test_different_outputs_fail(self, is_async):
        metric = ExactMatchMetric()
        test_case = make_test_case("ORD-1043", "ORD-1042")

        assert await measure(metric, test_case, is_async) == 0.0
        assert metric.success is False

    @pytest.mark.asyncio
    async def test_surrounding_whitespace_is_ignored(self):
        metric = ExactMatchMetric()
        test_case = make_test_case("  ORD-1042\n", "ORD-1042")

        assert await measure(metric, test_case, False) == 1.0

    @pytest.mark.parametrize(
        "actual_output",
        ["ord-1042", "ORD 1042", "ORD-1042.", "The order ID is ORD-1042"],
    )
    @pytest.mark.asyncio
    async def test_any_other_difference_fails(self, actual_output):
        metric = ExactMatchMetric()
        test_case = make_test_case(actual_output, "ORD-1042")

        assert await measure(metric, test_case, False) == 0.0
        assert metric.success is False

    def test_missing_expected_output_raises(self):
        metric = ExactMatchMetric()

        with pytest.raises(MissingTestCaseParamsError):
            metric.measure(make_test_case("ORD-1042"), _show_indicator=False)


class TestPatternMatchMetric:
    PATTERN = r"ORD-\d{4}"

    @sync_and_async
    @pytest.mark.asyncio
    async def test_matching_output_passes(self, is_async):
        metric = PatternMatchMetric(pattern=self.PATTERN)

        assert await measure(metric, make_test_case("ORD-1042"), is_async) == 1
        assert metric.success is True

    @sync_and_async
    @pytest.mark.asyncio
    async def test_non_matching_output_fails(self, is_async):
        metric = PatternMatchMetric(pattern=self.PATTERN)

        assert await measure(metric, make_test_case("ORD-10"), is_async) == 0
        assert metric.success is False

    @pytest.mark.parametrize(
        "actual_output", ["The order ID is ORD-1042", "ORD-1042, shipped"]
    )
    @pytest.mark.asyncio
    async def test_the_whole_output_must_match(self, actual_output):
        metric = PatternMatchMetric(pattern=self.PATTERN)

        assert await measure(metric, make_test_case(actual_output), False) == 0
        assert metric.success is False

    @pytest.mark.asyncio
    async def test_surrounding_whitespace_is_ignored(self):
        metric = PatternMatchMetric(pattern=self.PATTERN)

        assert await measure(metric, make_test_case(" ORD-1042\n"), False) == 1

    @pytest.mark.asyncio
    async def test_case_sensitive_by_default(self):
        metric = PatternMatchMetric(pattern=self.PATTERN)

        assert await measure(metric, make_test_case("ord-1042"), False) == 0
        assert metric.success is False

    @pytest.mark.asyncio
    async def test_ignore_case_matches_other_case(self):
        metric = PatternMatchMetric(pattern=self.PATTERN, ignore_case=True)

        assert await measure(metric, make_test_case("ord-1042"), False) == 1
        assert metric.success is True

    def test_invalid_pattern_raises(self):
        with pytest.raises(ValueError, match="Invalid regex pattern"):
            PatternMatchMetric(pattern="ORD-(")
