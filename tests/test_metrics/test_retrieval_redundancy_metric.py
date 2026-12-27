import pytest

from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics.community import RetrievalRedundancyMetric
from deepeval.test_case import LLMTestCase, RetrievedContextData


def _test_case(retrieval_context):
    return LLMTestCase(
        input="Tell me about cats.",
        actual_output="Cats are great.",
        retrieval_context=retrieval_context,
    )


class TestRetrievalRedundancyMetric:
    """RetrievalRedundancyMetric is deterministic, no API key needed."""

    def test_distinct_passages_pass(self):
        metric = RetrievalRedundancyMetric()
        metric.measure(
            _test_case(
                [
                    "The cat sat on the mat.",
                    "Quantum mechanics explains particles.",
                    "Paris is the capital of France.",
                ]
            )
        )
        assert metric.score == 1.0
        assert metric.score_breakdown["overlap_ratio"] == 0.0
        assert metric.is_successful() is True

    def test_identical_passages_fail(self):
        metric = RetrievalRedundancyMetric(threshold=0.5)
        metric.measure(
            _test_case(
                [
                    "The cat sat on the mat.",
                    "The cat sat on the mat.",
                ]
            )
        )
        assert metric.score == 0.0
        assert metric.score_breakdown["redundant_pairs"] == 1.0
        assert metric.is_successful() is False

    def test_partial_redundancy(self):
        metric = RetrievalRedundancyMetric(threshold=0.5)
        metric.measure(
            _test_case(
                [
                    "The cat sat on the mat.",
                    "The cat sat on the mat.",
                    "Paris is the capital of France.",
                ]
            )
        )
        assert metric.score == pytest.approx(1 - 1 / 3)
        assert metric.score_breakdown["total_pairs"] == 3.0

    def test_single_passage_passes(self):
        metric = RetrievalRedundancyMetric()
        metric.measure(_test_case(["Only one passage."]))
        assert metric.score == 1.0

    def test_retrieved_context_data_supported(self):
        metric = RetrievalRedundancyMetric()
        metric.measure(
            _test_case(
                [
                    RetrievedContextData(
                        context="The cat sat on the mat.",
                        source="a",
                    ),
                    RetrievedContextData(
                        context="Dogs bark at night.",
                        source="b",
                    ),
                ]
            )
        )
        assert metric.score == 1.0

    def test_invalid_threshold_rejected(self):
        with pytest.raises(ValueError):
            RetrievalRedundancyMetric(similarity_threshold=0)

    def test_invalid_ngram_rejected(self):
        with pytest.raises(ValueError):
            RetrievalRedundancyMetric(ngram_n=0)

    @pytest.mark.parametrize("ngram_n", [1.5, 2.0, True, False, "2", None, -1])
    def test_invalid_ngram_type_or_value_rejected(self, ngram_n):
        with pytest.raises(ValueError, match="positive integer"):
            RetrievalRedundancyMetric(ngram_n=ngram_n)

    @pytest.mark.parametrize(
        "passages, ngram_n, redundant_pairs",
        [
            (["cat", "cat"], 2, 1),
            ([" CAT ", "cat"], 2, 1),
            (["cat", "dog"], 2, 0),
            (["cat sat", "cat sat"], 3, 1),
            (["cat sat", "sat cat"], 3, 0),
            (["cat sat", "cat"], 3, 0),
            (["cat", "cat sat"], 2, 0),
            (["!!!", "!!!"], 2, 1),
            (["cat!", "cat"], 2, 0),
            (["", "   "], 2, 0),
            (["", "cat"], 2, 0),
            (["cat", "cat", "dog"], 2, 1),
            (["cat", "cat"], 1, 1),
            (["cat sat", "cat sat"], 2, 1),
        ],
    )
    def test_short_passage_overlap(self, passages, ngram_n, redundant_pairs):
        metric = RetrievalRedundancyMetric(ngram_n=ngram_n)
        total_pairs = len(passages) * (len(passages) - 1) // 2
        assert metric.measure(_test_case(passages)) == pytest.approx(
            1 - redundant_pairs / total_pairs
        )
        assert metric.score_breakdown["redundant_pairs"] == redundant_pairs
        assert metric.score_breakdown["total_pairs"] == total_pairs

    @pytest.mark.asyncio
    async def test_short_structured_passages_async_matches_sync(self):
        test_case = _test_case(
            [
                RetrievedContextData(context="CAT", source="a"),
                RetrievedContextData(context="cat", source="b"),
            ]
        )
        metric = RetrievalRedundancyMetric()
        assert metric.measure(test_case) == 0.0
        assert await metric.a_measure(test_case) == 0.0

    def test_missing_retrieval_context_raises(self):
        metric = RetrievalRedundancyMetric()
        with pytest.raises(MissingTestCaseParamsError):
            metric.measure(LLMTestCase(input="Tell me.", actual_output="Cats."))

    @pytest.mark.asyncio
    async def test_async_measure_matches_sync(self):
        metric = RetrievalRedundancyMetric()
        score = await metric.a_measure(
            _test_case(["Same passage here.", "Same passage here."])
        )
        assert score == 0.0
