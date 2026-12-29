from deepeval.metrics import AgentLoopDetectionMetric, ExactMatchMetric
from deepeval.test_run.api import MetricData
from deepeval.test_run.cache import Cache, CachedMetricData, CachedTestCase


def test_trace_scores_are_not_reused_from_a_text_only_cache_key():
    loop = AgentLoopDetectionMetric()
    exact = ExactMatchMetric()
    cached = CachedTestCase(
        cached_metrics_data=[
            CachedMetricData(
                metric_data=MetricData(name=metric.__name__, score=1.0),
                metric_configuration=Cache.create_metric_configuration(metric),
            )
            for metric in (loop, exact)
        ]
    )

    # Same final text can follow a single query or a loop of identical queries.
    assert Cache.get_metric_data(loop, cached) is None
    assert Cache.get_metric_data(exact, cached) is cached.cached_metrics_data[1]
