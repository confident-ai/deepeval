import pytest

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run.cache import global_test_run_cache_manager


@pytest.mark.parametrize("counts", [(123, 5), (0, 5), (7, 0), (None, None)])
def test_async_cache_hit_preserves_token_counts(counts, monkeypatch, tmp_path):
    calls = []

    class CountingMetric(BaseMetric):
        threshold = 0.5

        def measure(self, test_case, *args, **kwargs):
            calls.append(test_case.input)
            self.input_tokens, self.output_tokens = counts
            self.score = 1.0
            return self.score

        async def a_measure(self, test_case, *args, **kwargs):
            return self.measure(test_case)

    cache = global_test_run_cache_manager
    monkeypatch.setattr(cache, "cache_file_name", str(tmp_path / "cache.json"))
    monkeypatch.setattr(
        cache, "temp_cache_file_name", str(tmp_path / "tmp.json")
    )
    monkeypatch.setattr(cache, "disable_write_cache", False)

    def run(run_async):
        # Reload from disk to catch any lost counts written back to the cache.
        monkeypatch.setattr(cache, "cached_test_run", None)
        monkeypatch.setattr(cache, "temp_cached_test_run", None)
        result = evaluate(
            test_cases=[LLMTestCase(input="question", actual_output="answer")],
            metrics=[CountingMetric()],
            async_config=AsyncConfig(run_async=run_async),
            cache_config=CacheConfig(use_cache=True),
            display_config=DisplayConfig(
                show_indicator=False,
                print_results=False,
                inspect_after_run=False,
            ),
        )
        data = result.test_results[0].metrics_data[0]
        return data.input_tokens, data.output_tokens

    assert run(run_async=False) == counts
    cached = run(run_async=True)
    reread = run(run_async=False)
    assert calls == ["question"]
    assert cached == reread == counts
