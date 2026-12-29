import pytest

from deepeval import evaluate
from deepeval.classifiers.base_classifier import BaseClassifier, Label
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run.cache import global_test_run_cache_manager


@pytest.mark.parametrize("retry_async", [True, False])
def test_async_failure_does_not_cache_partial_score(
    retry_async, monkeypatch, tmp_path
):
    calls = {"complete": 0, "interrupted": 0, "classifier": 0}

    class Greeting(BaseClassifier):
        name = "Greeting"
        labels = [Label(name="greeting"), Label(name="other")]

        def classify(self, test_case, **kwargs):
            calls["classifier"] += 1
            self.label = "greeting"
            return self.label

        async def a_classify(self, test_case, **kwargs):
            return self.classify(test_case)

    class LocalMetric(BaseMetric):
        threshold = 0.5

        def __init__(self, name):
            self.name = name

        @property
        def __name__(self):
            return self.name

        def measure(self, test_case, *args, **kwargs):
            calls[self.name] += 1
            self.score = 1.0
            if self.name == "interrupted":
                if calls[self.name] == 1:
                    # A judge can compute a score before generating its reason.
                    raise RuntimeError("reason unavailable")
                self.score = 0.0
            return self.score

        async def a_measure(self, test_case, *args, **kwargs):
            return self.measure(test_case)

    cache = global_test_run_cache_manager
    monkeypatch.setattr(cache, "cache_file_name", str(tmp_path / "cache.json"))
    monkeypatch.setattr(
        cache, "temp_cache_file_name", str(tmp_path / "temp.json")
    )
    monkeypatch.setattr(cache, "disable_write_cache", False)

    def run(run_async):
        monkeypatch.setattr(cache, "cached_test_run", None)
        monkeypatch.setattr(cache, "temp_cached_test_run", None)
        case = LLMTestCase(
            input="hello",
            actual_output="hello",
            expected_labels={"Greeting": "greeting"},
        )
        return evaluate(
            test_cases=[case],
            metrics=[LocalMetric("complete"), LocalMetric("interrupted")],
            classifiers=[Greeting()],
            async_config=AsyncConfig(run_async=run_async),
            cache_config=CacheConfig(use_cache=True),
            display_config=DisplayConfig(
                show_indicator=False,
                print_results=False,
                inspect_after_run=False,
            ),
        ).test_results[0]

    with pytest.raises(RuntimeError, match="reason unavailable"):
        run(True)
    result = run(retry_async)

    assert calls == {"complete": 1, "interrupted": 2, "classifier": 1}
    assert result.classifications[0].label == "greeting"
    assert [row.score for row in result.metrics_data] == [1.0, 0.0]
    assert result.success is False
