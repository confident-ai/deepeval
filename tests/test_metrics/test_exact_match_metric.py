from deepeval import evaluate
from deepeval.metrics import ExactMatchMetric
from deepeval.test_case import LLMTestCase


class TestExactMatchMetric:
    """Tests for ExactMatchMetric."""

    def test_normal_sync_metric_measure(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="We offer a 30-day full refund at no extra cost.",
        )
        metric = ExactMatchMetric()
        metric.measure(test_case)

        assert metric.score == 1.0
        assert metric.reason is not None
        assert metric.success is True

    def test_exact_match_with_whitespace(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="  We offer a 30-day full refund at no extra cost.  ",
        )
        metric = ExactMatchMetric()
        metric.measure(test_case)

        assert metric.score == 1.0
        assert metric.success is True

    def test_exact_match_mismatch(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="We offer a 60-day full refund at no extra cost.",
        )
        metric = ExactMatchMetric()
        metric.measure(test_case)

        assert metric.score == 0.0
        assert metric.success is False

    def test_normal_evaluate_method(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="We offer a 30-day full refund at no extra cost.",
        )

        metric = ExactMatchMetric()

        results = evaluate([test_case], [metric])

        assert results is not None
