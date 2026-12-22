import asyncio
from dataclasses import dataclass

import pytest

from deepeval.metrics.community import FrameLangContractMetric
from deepeval.test_case import LLMTestCase


@dataclass
class _Issue:
    code: str
    message: str


@dataclass
class _Report:
    ok: bool
    issues: tuple = ()


class _Registry:
    def __init__(self, report):
        self.report = report
        self.calls = []

    def validate(self, output, task):
        self.calls.append((output, task))
        return self.report


def _case(output):
    return LLMTestCase(input="return JSON", actual_output=output)


def test_valid_contract_scores_one_without_model_call():
    task = object()
    registry = _Registry(_Report(True))
    metric = FrameLangContractMetric(task, validator_registry=registry)

    assert metric.measure(_case('{"id": 1}')) == 1.0
    assert metric.success is True
    assert metric.model is None
    assert registry.calls == [('{"id": 1}', task)]
    assert "passed" in metric.reason.lower()


def test_invalid_contract_scores_zero_and_exposes_issue_codes():
    metric = FrameLangContractMetric(
        object(),
        validator_registry=_Registry(
            _Report(False, (_Issue("schema_required", "$.total is required"),))
        ),
    )

    assert metric.measure(_case('{"id": 1}')) == 0.0
    assert metric.success is False
    assert "schema_required" in metric.reason
    assert "$.total is required" in metric.reason


def test_threshold_none_is_score_only_mode():
    metric = FrameLangContractMetric(
        object(), threshold=None, validator_registry=_Registry(_Report(False))
    )

    assert metric.measure(_case("bad")) == 0.0
    assert metric.success is None


def test_reason_can_be_disabled():
    metric = FrameLangContractMetric(
        object(),
        include_reason=False,
        validator_registry=_Registry(_Report(False)),
    )

    metric.measure(_case("bad"))
    assert metric.reason is None


def test_async_measure_uses_same_deterministic_result():
    metric = FrameLangContractMetric(
        object(), validator_registry=_Registry(_Report(False))
    )

    assert asyncio.run(metric.a_measure(_case("bad"))) == 0.0
    assert metric.success is False


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        FrameLangContractMetric(object(), threshold=threshold, validator_registry=_Registry(_Report(True)))


def test_rejects_registry_without_validate_method():
    with pytest.raises(TypeError, match="validate"):
        FrameLangContractMetric(object(), validator_registry=object())
