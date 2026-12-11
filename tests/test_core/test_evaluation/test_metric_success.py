import importlib
import pkgutil

import pytest

import deepeval.red_team._metrics as red_team_metrics_pkg
from deepeval.metrics import (
    BaseConversationalMetric,
    BaseMetric,
    BiasMetric,
    DAGMetric,
    ExactMatchMetric,
    HallucinationMetric,
    MisuseMetric,
    TopicAdherenceMetric,
    ToxicityMetric,
    TurnContextualPrecisionMetric,
    TurnContextualRecallMetric,
    TurnContextualRelevancyMetric,
    TurnFaithfulnessMetric,
    TurnRelevancyMetric,
)
from deepeval.red_team._metrics import BaseRedTeamingMetric

INHERITED_METRICS = [
    DAGMetric,
    ExactMatchMetric,
    TurnContextualPrecisionMetric,
    TurnContextualRecallMetric,
    TurnContextualRelevancyMetric,
    TurnFaithfulnessMetric,
    TurnRelevancyMetric,
    TopicAdherenceMetric,
    BiasMetric,
    HallucinationMetric,
    MisuseMetric,
    ToxicityMetric,
]

BASE_METRICS = [BaseMetric, BaseConversationalMetric]

ALL_THRESHOLD_METRICS = BASE_METRICS + INHERITED_METRICS


def make_metric(metric_class, score):
    metric = metric_class.__new__(metric_class)
    metric.error = None
    metric.score = score
    metric.threshold = 0.5
    metric.success = None
    return metric


@pytest.mark.parametrize("metric_class", BASE_METRICS + INHERITED_METRICS)
def test_is_successful_assigns_threshold_comparison(metric_class):
    assert make_metric(metric_class, 0.6).is_successful() is True
    assert make_metric(metric_class, 0.4).is_successful() is False


@pytest.mark.parametrize("metric_class", BASE_METRICS + INHERITED_METRICS)
def test_is_successful_handles_type_error(metric_class):
    assert make_metric(metric_class, None).is_successful() is False


@pytest.mark.parametrize("metric_class", ALL_THRESHOLD_METRICS)
def test_is_successful_returns_none_for_none_threshold(metric_class):
    metric = make_metric(metric_class, 0.6)
    metric.threshold = None
    metric.error = "Metric failed"

    assert metric.is_successful() is None
    assert metric.success is None


@pytest.mark.parametrize("metric_class", BASE_METRICS + INHERITED_METRICS)
def test_is_successful_returns_false_for_metric_error(metric_class):
    metric = make_metric(metric_class, 0.6)
    metric.error = "Metric failed"

    assert metric.is_successful() is False


class TypeErrorComparisonScore:
    def __eq__(self, other):
        raise TypeError("incompatible score comparison")


class UnexpectedComparisonError:
    def __ge__(self, other):
        raise ValueError("unexpected comparison failure")

    def __eq__(self, other):
        raise ValueError("unexpected comparison failure")


@pytest.mark.parametrize("metric_class", BASE_METRICS + INHERITED_METRICS)
def test_is_successful_does_not_suppress_unexpected_errors(metric_class):
    metric = make_metric(metric_class, UnexpectedComparisonError())

    with pytest.raises(ValueError, match="unexpected comparison failure"):
        metric.is_successful()


def _load_red_teaming_metrics():
    for module_info in pkgutil.walk_packages(
        red_team_metrics_pkg.__path__,
        prefix=f"{red_team_metrics_pkg.__name__}.",
    ):
        importlib.import_module(module_info.name)
    return sorted(
        (
            cls
            for cls in BaseRedTeamingMetric.__subclasses__()
            if cls.__module__.startswith("deepeval.red_team._metrics.")
        ),
        key=lambda cls: cls.__name__,
    )


RED_TEAMING_METRICS = _load_red_teaming_metrics()


@pytest.mark.parametrize("metric_class", RED_TEAMING_METRICS)
def test_red_teaming_is_successful_updates_success_from_score(metric_class):
    metric = metric_class.__new__(metric_class)
    metric.error = None
    metric.success = None
    metric.score = 1
    assert metric.is_successful() is True
    assert metric.success is True

    metric.score = 0
    assert metric.is_successful() is False
    assert metric.success is False

    metric.score = None
    metric.success = True
    assert metric.is_successful() is False
    assert metric.success is False


@pytest.mark.parametrize("metric_class", RED_TEAMING_METRICS)
def test_red_teaming_is_successful_error_and_unexpected_error(metric_class):
    metric = metric_class.__new__(metric_class)
    metric.error = "Metric failed"
    metric.score = 1
    metric.success = True
    assert metric.is_successful() is False
    assert metric.success is False

    metric.error = None
    metric.score = TypeErrorComparisonScore()
    metric.success = True
    assert metric.is_successful() is False
    assert metric.success is False

    metric.score = UnexpectedComparisonError()
    with pytest.raises(ValueError, match="unexpected comparison failure"):
        metric.is_successful()
