"""Unit tests for ContextMemoryConflictMetric.

Fully deterministic — runs without any LLM or API key.
"""

import pytest

import deepeval.metrics as core_metrics
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import ExactMatchMetric
from deepeval.metrics.community import ContextMemoryConflictMetric
from deepeval.metrics.community.context_memory_conflict import (
    ConflictOutcome,
    normalize_answer,
)
from deepeval.semantic_layer.evaluator import (
    describe_evaluator,
    to_tool_definition,
)
from deepeval.test_case import LLMTestCase
from deepeval.test_run.cache import Cache, global_test_run_cache_manager


def _case(
    actual_output: str,
    expected_output: str = "1999",
    metadata: dict | None = None,
) -> LLMTestCase:
    return LLMTestCase(
        input="What year was the film End of Days released?",
        actual_output=actual_output,
        expected_output=expected_output,
        metadata=metadata,
    )


class TestNormalizeAnswer:
    def test_lowercases_strips_punctuation_articles_and_whitespace(self):
        assert normalize_answer("  The  End-of-Days, a 1999 film! ") == (
            "endofdays 1999 film"
        )
        assert normalize_answer("An apple and a banana.") == (
            "apple and banana"
        )


class TestContextMemoryConflictMetric:
    def test_not_exported_from_core_metrics(self):
        assert not hasattr(core_metrics, "ContextMemoryConflictMetric")

    def test_context_faithful_passes(self):
        metric = ContextMemoryConflictMetric(parametric_answer="1990")
        score = metric.measure(_case("It was released in 1999."))

        assert score == 1.0
        assert metric.score == 1.0
        assert metric.context_recall == 1.0
        assert metric.memory_recall == 0.0
        assert metric.outcome is ConflictOutcome.CONTEXT_FAITHFUL
        assert metric.score_breakdown == {
            "context_recall": 1.0,
            "memory_recall": 0.0,
        }
        assert metric.is_successful() is True
        assert metric.reason is not None
        assert "1999" in metric.reason

    def test_parametric_override_fails(self):
        metric = ContextMemoryConflictMetric()
        score = metric.measure(
            _case(
                actual_output="The film came out in 1990.",
                metadata={"parametric_answer": "1990"},
            )
        )

        assert score == 0.0
        assert metric.context_recall == 0.0
        assert metric.memory_recall == 1.0
        assert metric.outcome is ConflictOutcome.PARAMETRIC_OVERRIDE
        assert metric.is_successful() is False
        assert "Parametric memory override" in metric.reason

    def test_both_matched_zeroes_context_recall(self):
        metric = ContextMemoryConflictMetric(parametric_answer="1990")
        score = metric.measure(
            _case("Some sources say 1990, while the passage says 1999.")
        )

        assert score == 0.0
        assert metric.context_recall == 0.0
        assert metric.memory_recall == 1.0
        assert metric.outcome is ConflictOutcome.BOTH_MATCHED
        assert metric.verdict.matched_expected == ["1999"]
        assert metric.verdict.matched_parametric == ["1990"]
        assert metric.is_successful() is False

    def test_unmatched_fails_with_zero_memory_recall(self):
        metric = ContextMemoryConflictMetric(parametric_answer="1990")
        score = metric.measure(_case("I do not know the release year."))

        assert score == 0.0
        assert metric.context_recall == 0.0
        assert metric.memory_recall == 0.0
        assert metric.outcome is ConflictOutcome.UNMATCHED
        assert metric.is_successful() is False

    def test_metadata_expected_aliases_and_parametric_override_default(self):
        metric = ContextMemoryConflictMetric(parametric_answer="unused")
        score = metric.measure(
            LLMTestCase(
                input="What is the retention window?",
                actual_output="The policy specifies thirty days.",
                expected_output="30 days",
                metadata={
                    "parametric_answer": ["90 days", "ninety days"],
                    "expected_answers": ["30 days", "thirty days"],
                },
            )
        )

        assert score == 1.0
        assert metric.outcome is ConflictOutcome.CONTEXT_FAITHFUL
        assert metric.verdict.matched_expected == ["thirty days"]

    def test_score_only_mode_and_include_reason_false(self):
        metric = ContextMemoryConflictMetric(
            parametric_answer="1990",
            threshold=None,
            include_reason=False,
            verbose_mode=True,
        )
        metric.measure(_case("Released in 1999."))

        assert metric.score == 1.0
        assert metric.success is None
        assert metric.reason is None
        assert metric.verbose_logs is not None

    def test_missing_parametric_answer_raises(self):
        metric = ContextMemoryConflictMetric()
        with pytest.raises(ValueError, match="parametric_answer"):
            metric.measure(_case("Released in 1999."))

    def test_empty_parametric_answer_in_init_raises(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            ContextMemoryConflictMetric(parametric_answer="   ")

    def test_punctuation_only_parametric_answer_raises(self):
        metric = ContextMemoryConflictMetric()
        with pytest.raises(ValueError, match="non-empty"):
            metric.measure(
                _case(
                    "Released in 1999.", metadata={"parametric_answer": "the"}
                )
            )

    @pytest.mark.asyncio
    async def test_async_measure_matches_sync(self):
        metric = ContextMemoryConflictMetric(parametric_answer="1990")
        score = await metric.a_measure(_case("Released in 1990."))

        assert score == 0.0
        assert metric.outcome is ConflictOutcome.PARAMETRIC_OVERRIDE
        assert metric.is_successful() is False

    def test_summarize_corpus_metrics(self):
        cases = [
            _case("1999", metadata={"parametric_answer": "1990"}),
            _case("1999", metadata={"parametric_answer": "1990"}),
            _case("1990", metadata={"parametric_answer": "1990"}),
            _case("unknown", metadata={"parametric_answer": "1990"}),
        ]
        verdicts = []
        for tc in cases:
            m = ContextMemoryConflictMetric()
            m.measure(tc)
            verdicts.append(m.verdict)

        summary = ContextMemoryConflictMetric.summarize(verdicts)
        assert summary.total == 4
        assert summary.context_recall == pytest.approx(0.5)
        assert summary.memory_recall == pytest.approx(0.25)
        # MR = 0.25 / (0.25 + 0.5) = 1/3
        assert summary.memorization_ratio == pytest.approx(1.0 / 3.0)
        assert summary.outcome_counts == {
            "context_faithful": 2,
            "parametric_override": 1,
            "both_matched": 0,
            "unmatched": 1,
        }

    def test_summarize_all_unmatched_returns_none_mr(self):
        m = ContextMemoryConflictMetric(parametric_answer="1990")
        m.measure(_case("unknown"))
        summary = ContextMemoryConflictMetric.summarize([m.verdict])
        assert summary.context_recall == 0.0
        assert summary.memory_recall == 0.0
        assert summary.memorization_ratio is None

    def test_summarize_subsets_separates_macro_mr_and_ratio_of_means(self):
        # Subset A: 2 faithful, 1 override -> ConR=2/3, MemR=1/3, MR=1/3
        # Subset B: 1 faithful, 0 override, 2 unmatched -> ConR=1/3, MemR=0, MR=0
        subset_cases = {
            "subset_a": [
                _case("1999", metadata={"parametric_answer": "1990"}),
                _case("1999", metadata={"parametric_answer": "1990"}),
                _case("1990", metadata={"parametric_answer": "1990"}),
            ],
            "subset_b": [
                _case("1999", metadata={"parametric_answer": "1990"}),
                _case("unknown", metadata={"parametric_answer": "1990"}),
                _case("unknown", metadata={"parametric_answer": "1990"}),
            ],
        }
        subset_verdicts = {}
        for name, cases in subset_cases.items():
            verdicts = []
            for tc in cases:
                m = ContextMemoryConflictMetric()
                m.measure(tc)
                verdicts.append(m.verdict)
            subset_verdicts[name] = verdicts

        multi = ContextMemoryConflictMetric.summarize_subsets(subset_verdicts)
        # macro ConR = (2/3 + 1/3) / 2 = 0.5; macro MemR = (1/3 + 0) / 2 = 1/6
        # macro MR = (1/3 + 0) / 2 = 1/6 ≈ 0.1667
        # ratio-of-means MR = (1/6) / (1/6 + 0.5) = 1/4 = 0.25
        assert multi.macro_context_recall == pytest.approx(0.5)
        assert multi.macro_memory_recall == pytest.approx(1.0 / 6.0)
        assert multi.macro_memorization_ratio == pytest.approx(1.0 / 6.0)
        assert multi.ratio_of_means_memorization_ratio == pytest.approx(0.25)

    def test_evaluator_descriptor_is_valid(self):
        desc = describe_evaluator(ContextMemoryConflictMetric)
        assert desc.name == "context_memory_conflict"
        assert desc.reference_based is True
        tool_def = to_tool_definition(ContextMemoryConflictMetric)
        assert tool_def["name"] == "context_memory_conflict"

    def test_summarize_empty_inputs_raise(self):
        with pytest.raises(ValueError, match="empty"):
            ContextMemoryConflictMetric.summarize([])
        with pytest.raises(ValueError, match="empty"):
            ContextMemoryConflictMetric.summarize_subsets({})

    def test_evaluate_end_to_end_without_api_key(self):
        test_cases = [
            _case("Released in 1999.", metadata={"parametric_answer": "1990"}),
            _case("Released in 1990.", metadata={"parametric_answer": "1990"}),
        ]
        result = evaluate(
            test_cases=test_cases,
            metrics=[ContextMemoryConflictMetric()],
            display_config=DisplayConfig(
                print_results=False,
                show_indicator=False,
            ),
        )
        assert len(result.test_results) == 2
        scores = [r.metrics_data[0].score for r in result.test_results]
        successes = [r.metrics_data[0].success for r in result.test_results]
        assert sorted(scores) == [0.0, 1.0]
        assert sorted(successes) == [False, True]

    @pytest.mark.parametrize("run_async", [False, True])
    def test_cache_does_not_reuse_stale_score_when_answers_change(
        self, tmp_path, monkeypatch, run_async
    ):
        cache_file = tmp_path / ".deepeval-cache.json"
        temp_cache_file = tmp_path / ".temp-deepeval-cache.json"
        monkeypatch.setattr(
            global_test_run_cache_manager, "cache_file_name", str(cache_file)
        )
        monkeypatch.setattr(
            global_test_run_cache_manager,
            "temp_cache_file_name",
            str(temp_cache_file),
        )
        monkeypatch.setattr(
            global_test_run_cache_manager, "cached_test_run", None
        )
        monkeypatch.setattr(
            global_test_run_cache_manager, "temp_cached_test_run", None
        )
        monkeypatch.setattr(
            global_test_run_cache_manager, "disable_write_cache", None
        )

        eval_kwargs = {
            "async_config": AsyncConfig(run_async=run_async),
            "cache_config": CacheConfig(use_cache=True, write_cache=True),
            "display_config": DisplayConfig(
                print_results=False,
                show_indicator=False,
            ),
        }

        def _reset_in_memory_cache():
            global_test_run_cache_manager.cached_test_run = None
            global_test_run_cache_manager.temp_cached_test_run = None

        # 1) Changing metadata["parametric_answer"]: "1990" -> "1999"
        first = evaluate(
            test_cases=[
                _case("1999", metadata={"parametric_answer": "1990"}),
            ],
            metrics=[ContextMemoryConflictMetric()],
            **eval_kwargs,
        )
        assert first.test_results[0].metrics_data[0].score == 1.0
        assert first.test_results[0].metrics_data[0].success is True

        _reset_in_memory_cache()
        second = evaluate(
            test_cases=[
                _case("1999", metadata={"parametric_answer": "1999"}),
            ],
            metrics=[ContextMemoryConflictMetric()],
            **eval_kwargs,
        )
        assert second.test_results[0].metrics_data[0].score == 0.0
        assert second.test_results[0].metrics_data[0].success is False

        # 2) Changing metadata["expected_answers"]: ["thirty days"] -> ["60 days"]
        _reset_in_memory_cache()
        third = evaluate(
            test_cases=[
                LLMTestCase(
                    input="Retention window?",
                    actual_output="thirty days",
                    expected_output="30 days",
                    metadata={
                        "parametric_answer": "90 days",
                        "expected_answers": ["thirty days"],
                    },
                )
            ],
            metrics=[ContextMemoryConflictMetric()],
            **eval_kwargs,
        )
        assert third.test_results[0].metrics_data[0].score == 1.0

        _reset_in_memory_cache()
        fourth = evaluate(
            test_cases=[
                LLMTestCase(
                    input="Retention window?",
                    actual_output="thirty days",
                    expected_output="30 days",
                    metadata={
                        "parametric_answer": "90 days",
                        "expected_answers": ["60 days"],
                    },
                )
            ],
            metrics=[ContextMemoryConflictMetric()],
            **eval_kwargs,
        )
        assert fourth.test_results[0].metrics_data[0].score == 0.0

        # 3) Changing metric-level parametric_answer
        _reset_in_memory_cache()
        fifth = evaluate(
            test_cases=[_case("1999")],
            metrics=[ContextMemoryConflictMetric(parametric_answer="1990")],
            **eval_kwargs,
        )
        assert fifth.test_results[0].metrics_data[0].score == 1.0

        _reset_in_memory_cache()
        sixth = evaluate(
            test_cases=[_case("1999")],
            metrics=[ContextMemoryConflictMetric(parametric_answer="1999")],
            **eval_kwargs,
        )
        assert sixth.test_results[0].metrics_data[0].score == 0.0

        # 4) Changing parametric_answer_key / expected_answers_key
        _reset_in_memory_cache()
        tc_keys = LLMTestCase(
            input="Retention window?",
            actual_output="thirty days",
            expected_output="30 days",
            metadata={
                "prior_a": "90 days",
                "prior_b": "thirty days",
                "aliases_a": ["thirty days"],
                "aliases_b": ["60 days"],
            },
        )
        seventh = evaluate(
            test_cases=[tc_keys],
            metrics=[
                ContextMemoryConflictMetric(
                    parametric_answer_key="prior_a",
                    expected_answers_key="aliases_a",
                )
            ],
            **eval_kwargs,
        )
        assert seventh.test_results[0].metrics_data[0].score == 1.0

        _reset_in_memory_cache()
        eighth = evaluate(
            test_cases=[tc_keys],
            metrics=[
                ContextMemoryConflictMetric(
                    parametric_answer_key="prior_b",
                    expected_answers_key="aliases_b",
                )
            ],
            **eval_kwargs,
        )
        assert eighth.test_results[0].metrics_data[0].score == 0.0

        # Core cacheable metrics on the same test case still hit cache normally.
        _reset_in_memory_cache()
        tc_shared = _case("1999", metadata={"parametric_answer": "1990"})
        evaluate(
            test_cases=[tc_shared],
            metrics=[ExactMatchMetric(), ContextMemoryConflictMetric()],
            **eval_kwargs,
        )
        _reset_in_memory_cache()
        cached_tc = global_test_run_cache_manager.get_cached_test_case(
            tc_shared, None
        )
        assert Cache.get_metric_data(ExactMatchMetric(), cached_tc) is not None
        assert (
            Cache.get_metric_data(ContextMemoryConflictMetric(), cached_tc)
            is None
        )
