"""Optional regression tests for the local historical evidence example."""

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("asof_guard"),
    "optional AsOf Guard example dependency",
)
class TestAsOfEvidence(unittest.TestCase):
    def test_complete_scope(self):
        from asof_evidence import replay

        for mode, strict in (("clean", 2), ("future", 1)):
            with self.subTest(mode=mode):
                result = replay(mode)
                self.assertEqual(result["membership"], 2)
                self.assertEqual(result["strict"], strict)
                self.assertEqual(result["suite_strict"], strict)
                self.assertTrue(result["coverage_complete"])
                self.assertEqual(result["complete_suite_passed"], strict == 2)

    def test_sdk_pass_and_refusal(self):
        from asof_evidence import AsOfEvidenceMetric, capture_cases
        from deepeval import assert_test

        corpus, plan, good, _, _ = capture_cases("clean")
        _, _, bad, _, _ = capture_cases("future")
        query = plan["cases"][0]["query"]
        self.assertEqual(good[0].actual_output, bad[0].actual_output)
        for run_async in (False, True):
            with self.subTest(run_async=run_async):
                assert_test(
                    good[0],
                    [AsOfEvidenceMetric(corpus, query)],
                    run_async=run_async,
                )
                with self.assertRaises(AssertionError):
                    assert_test(
                        bad[0],
                        [AsOfEvidenceMetric(corpus, query)],
                        run_async=run_async,
                    )

    def test_missing_cases_and_context_refuse(self):
        from asof_evidence import AsOfEvidenceMetric, capture_cases, LLMTestCase
        from asof_guard import grade_context_suite

        corpus, plan, cases, obs, ctx = capture_cases("clean")
        metric = AsOfEvidenceMetric(corpus, plan["cases"][0]["query"])
        invalid = LLMTestCase(
            input=cases[0].input,
            actual_output=cases[0].actual_output,
            retrieval_context=None,
        )
        self.assertEqual(metric.measure(invalid), 0)
        obs["observations"].pop()
        ctx["contexts"].pop()
        report = grade_context_suite(
            corpus,
            obs,
            ctx,
            query_plan=plan,
            require_known_context=True,
            require_capture_id=True,
        )
        self.assertFalse(report["all_passed"])
        self.assertFalse(report["context_coverage"]["complete"])
