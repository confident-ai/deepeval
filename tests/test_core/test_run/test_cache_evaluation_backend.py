import pytest

from deepeval.classifiers import Classifier
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_run.cache import (
    Cache,
    ClassifierConfiguration,
    MetricConfiguration,
)
from tests.test_metrics.system_one_fakes import CannedLLM, FakeSystemOneModel


def metric(mode, decision_name="shared-model"):
    return AnswerRelevancyMetric(
        model=CannedLLM(name="shared-model"),
        system_one_model=FakeSystemOneModel(name=decision_name),
        eval_mode=mode,
    )


def stored_metric(value):
    return MetricConfiguration.model_validate_json(
        Cache.create_metric_configuration(value).model_dump_json()
    )


@pytest.mark.parametrize(
    "old_mode,new_mode",
    [("llm", "hybrid"), ("llm", "system_one"), ("hybrid", "system_one")],
)
def test_switching_evaluation_mode_invalidates_cached_score(old_mode, new_mode):
    assert not Cache.same_metric_configs(
        metric(new_mode), stored_metric(metric(old_mode))
    )


def test_switching_hybrid_decision_model_invalidates_cached_score():
    assert not Cache.same_metric_configs(
        metric("hybrid", "new-decision-model"), stored_metric(metric("hybrid"))
    )


@pytest.mark.parametrize("mode", ["llm", "hybrid", "system_one"])
def test_identical_backend_reuses_serialized_cache(mode):
    assert Cache.same_metric_configs(metric(mode), stored_metric(metric(mode)))


def test_legacy_cache_without_backend_does_not_match_hybrid_metric():
    data = Cache.create_metric_configuration(metric("hybrid")).model_dump()
    data.pop("eval_mode", None)
    data.pop("system_one_model", None)
    assert not Cache.same_metric_configs(
        metric("hybrid"), MetricConfiguration(**data)
    )


def classifier(mode):
    return Classifier(
        name="topic",
        labels=["pricing", "support"],
        model=CannedLLM(name="shared-model"),
        decision_model=FakeSystemOneModel(name="shared-model"),
        eval_mode=mode,
    )


def test_classifier_modes_do_not_share_cached_configuration():
    original = Cache.create_classifier_configuration(classifier("llm"))
    stored = ClassifierConfiguration.model_validate_json(
        original.model_dump_json()
    )
    assert stored != Cache.create_classifier_configuration(
        classifier("decision_model")
    )
    assert stored == Cache.create_classifier_configuration(classifier("llm"))
