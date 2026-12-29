from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams
from deepeval.test_run.cache import Cache, MetricConfiguration


class _StaticJudge(DeepEvalBaseLLM):
    def __init__(self):
        pass

    def load_model(self):
        return self

    def get_model_name(self):
        return "static-judge"

    def generate(self, prompt, schema=None):
        raise AssertionError("the cache comparison must not call the judge")

    async def a_generate(self, prompt, schema=None):
        raise AssertionError("the cache comparison must not call the judge")


LENIENT = [Rubric(score_range=(0, 10), expected_outcome="Any helpful reply.")]
STRICT = [
    Rubric(score_range=(0, 2), expected_outcome="No policy link."),
    Rubric(score_range=(3, 10), expected_outcome="Links the policy."),
]


def _geval(rubric=None):
    return GEval(
        name="Refund handling",
        criteria="Does the reply handle the refund request well?",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        rubric=rubric,
        model=_StaticJudge(),
    )


def _as_read_from_cache_file(configuration: MetricConfiguration):
    return MetricConfiguration.model_validate_json(
        configuration.model_dump_json()
    )


def test_changed_geval_rubric_does_not_reuse_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval(LENIENT))
    )

    assert not Cache.same_metric_configs(_geval(STRICT), cached)
    assert not Cache.same_metric_configs(_geval(), cached)


def test_same_geval_rubric_reuses_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval(STRICT))
    )

    assert Cache.same_metric_configs(_geval(STRICT), cached)


def test_geval_without_rubric_reuses_cached_score():
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval())
    )

    assert Cache.same_metric_configs(_geval(), cached)


def test_rubric_added_after_caching_does_not_reuse_cached_score():
    # Cache files written before the rubric was recorded look the same: the
    # entry has no rubric.
    cached = _as_read_from_cache_file(
        Cache.create_metric_configuration(_geval())
    )
    assert getattr(cached, "rubric", None) is None

    assert not Cache.same_metric_configs(_geval(STRICT), cached)


def test_evaluate_writes_temp_cache_once_per_case_and_hits_in_memory_duplicate(
    tmp_path, monkeypatch
):
    from deepeval.evaluate import evaluate
    from deepeval.evaluate.configs import (
        AsyncConfig,
        CacheConfig,
        DisplayConfig,
    )
    from deepeval.metrics import BaseMetric
    from deepeval.test_case import LLMTestCase
    from deepeval.test_run.cache import global_test_run_cache_manager

    calls = {"measure": 0, "save_to_temp": 0, "save_to_main": 0}

    class _ExactMetric(BaseMetric):
        def __init__(self):
            self.threshold = 0.5

        def measure(self, test_case: LLMTestCase) -> float:
            calls["measure"] += 1
            self.score = 1.0
            self.success = True
            self.reason = "ok"
            return self.score

        async def a_measure(self, test_case: LLMTestCase) -> float:
            return self.measure(test_case)

        def is_successful(self) -> bool:
            return self.success

        @property
        def __name__(self):
            return "Exact"

    monkeypatch.setattr(
        global_test_run_cache_manager,
        "cache_file_name",
        str(tmp_path / ".deepeval-cache.json"),
    )
    monkeypatch.setattr(
        global_test_run_cache_manager,
        "temp_cache_file_name",
        str(tmp_path / ".temp-deepeval-cache.json"),
    )
    orig_save = global_test_run_cache_manager.save_cached_test_run

    def _counting_save(*, to_temp: bool = False):
        if to_temp:
            calls["save_to_temp"] += 1
        else:
            calls["save_to_main"] += 1
        return orig_save(to_temp=to_temp)

    monkeypatch.setattr(
        global_test_run_cache_manager, "save_cached_test_run", _counting_save
    )

    tcs = [
        LLMTestCase(
            input=f"q{i}", actual_output=f"a{i}", expected_output=f"a{i}"
        )
        for i in range(3)
    ]

    for run_async in (True, False):
        sub = tmp_path / str(run_async)
        sub.mkdir()
        monkeypatch.setattr(
            global_test_run_cache_manager,
            "cache_file_name",
            str(sub / ".deepeval-cache.json"),
        )
        monkeypatch.setattr(
            global_test_run_cache_manager,
            "temp_cache_file_name",
            str(sub / ".temp-deepeval-cache.json"),
        )
        calls["measure"] = 0
        calls["save_to_temp"] = 0
        calls["save_to_main"] = 0
        global_test_run_cache_manager.cached_test_run = None
        global_test_run_cache_manager.temp_cached_test_run = None

        evaluate(
            test_cases=tcs + [tcs[0]],
            metrics=[_ExactMetric()],
            async_config=AsyncConfig(run_async=run_async),
            cache_config=CacheConfig(use_cache=True, write_cache=True),
            display_config=DisplayConfig(
                show_indicator=False, print_results=False
            ),
        )
        assert calls["measure"] == 3  # duplicate tcs[0] hit in-memory cache
        assert calls["save_to_temp"] == 5  # 1 initial create + 4 per-case saves
        assert calls["save_to_main"] == 1  # 1 initial create, 0 per-case saves
        assert (sub / ".deepeval-cache.json").exists()
