import pytest

from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.evaluate.execute import e2e
from deepeval.metrics import ExactMatchMetric, PatternMatchMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run import cache, test_run


@pytest.mark.parametrize("flaky", [False, True])
def test_sync_cache_uses_current_flaky_flag(tmp_path, monkeypatch, flaky):
    monkeypatch.chdir(tmp_path)
    case = LLMTestCase(
        input="status", actual_output="DENIED", expected_output="APPROVED"
    )

    def run(observe_only, use_cache):
        # Each run reads from disk, as in separate CLI invocations.
        monkeypatch.setattr(
            e2e, "global_test_run_cache_manager", cache.TestRunCacheManager()
        )
        return e2e.execute_test_cases(
            test_cases=[case],
            metrics=[
                PatternMatchMetric(pattern="[A-Z]+"),
                ExactMatchMetric(flaky=observe_only),
            ],
            test_run_manager=test_run.TestRunManager(),
            cache_config=CacheConfig(use_cache=use_cache),
            display_config=DisplayConfig(show_indicator=False),
        )[0]

    def fail_on_rescore(*args, **kwargs):
        pytest.fail("Changing flaky should reuse the cached Exact Match score")

    assert run(not flaky, use_cache=False).success is not flaky
    monkeypatch.setattr(ExactMatchMetric, "measure", fail_on_rescore)
    result = run(flaky, use_cache=True)
    exact = next(m for m in result.metrics_data if m.name == "Exact Match")
    assert exact.score == 0
    assert exact.success is False
    assert exact.flaky is flaky
    assert result.success is flaky
