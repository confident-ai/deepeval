from deepeval import evaluate
from deepeval.metrics import PatternMatchMetric
from deepeval.test_case import LLMTestCase


class TestPatternMatchMetric:
    """Tests for PatternMatchMetric."""

    def test_normal_sync_metric_measure(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            actual_output="user@example.com",
        )
        metric = PatternMatchMetric(pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
        metric.measure(test_case)

        assert metric.score == 1.0
        assert metric.reason is not None
        assert metric.success is True

    def test_pattern_match_no_match(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            actual_output="not-an-email",
        )
        metric = PatternMatchMetric(pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
        metric.measure(test_case)

        assert metric.score == 0.0
        assert metric.success is False

    def test_pattern_match_ignore_case(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            actual_output="USER@Example.COM",
        )

        # Matches only when ignore_case=True
        metric = PatternMatchMetric(
            pattern=r"^user@example\.com$", ignore_case=True
        )
        metric.measure(test_case)
        assert metric.score == 1.0
        assert metric.success is True

        # Fails when ignore_case=False
        metric_strict = PatternMatchMetric(
            pattern=r"^user@example\.com$", ignore_case=False
        )
        metric_strict.measure(test_case)
        assert metric_strict.score == 0.0
        assert metric_strict.success is False

    def test_normal_evaluate_method(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            actual_output="user@example.com",
        )

        metric = PatternMatchMetric(pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")

        results = evaluate([test_case], [metric])

        assert results is not None
