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


@dataclass(frozen=True)
class _CacheTask:
    name: str
    contract: dict


class _CacheValidator:
    name = "configured"

    def __init__(self, minimum):
        self.minimum = minimum

    def validate(self, output, task):
        return _Report(True)


class _CacheRegistry:
    def __init__(self, minimum):
        self._validators = {"configured": _CacheValidator(minimum)}

    def names_for(self, task):
        return ("configured",)

    def get(self, name):
        return self._validators.get(name)

    def validate(self, output, task):
        return _Report(True)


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


def test_cache_identity_tracks_task_contract_and_validator_configuration():
    task = _CacheTask(
        name="invoice",
        contract={"format": "json", "required": ["invoice_id"]},
    )
    equivalent_task = _CacheTask(
        name="invoice",
        contract={"required": ["invoice_id"], "format": "json"},
    )
    stricter_task = _CacheTask(
        name="invoice",
        contract={
            "format": "json",
            "required": ["invoice_id", "total"],
        },
    )

    metric = FrameLangContractMetric(task, validator_registry=_CacheRegistry(1))
    equivalent_metric = FrameLangContractMetric(
        equivalent_task, validator_registry=_CacheRegistry(1)
    )
    stricter_metric = FrameLangContractMetric(
        stricter_task, validator_registry=_CacheRegistry(1)
    )
    changed_validator_metric = FrameLangContractMetric(
        task, validator_registry=_CacheRegistry(2)
    )

    assert metric.__name__ == equivalent_metric.__name__
    assert metric.__name__ != stricter_metric.__name__
    assert metric.__name__ != changed_validator_metric.__name__


def test_uncacheable_registry_uses_instance_scoped_cache_identity():
    task = _CacheTask(name="invoice", contract={"required": ["invoice_id"]})
    first = FrameLangContractMetric(
        task, validator_registry=_Registry(_Report(True))
    )
    second = FrameLangContractMetric(
        task, validator_registry=_Registry(_Report(True))
    )

    assert first.__name__ != second.__name__


def test_default_registry_validates_real_framelang_task():
    framelang = pytest.importorskip("framelang")

    task = framelang.TaskSpec(
        name="invoice-json",
        prompt="Return an invoice as JSON.",
        output=framelang.OutputSpec(
            format="json",
            schema={
                "type": "object",
                "required": ["invoice_id", "total"],
                "properties": {
                    "invoice_id": {"type": "string", "minLength": 1},
                    "total": {"type": "number", "minimum": 0},
                },
                "additionalProperties": False,
            },
        ),
    )
    metric = FrameLangContractMetric(task)

    assert (
        metric.measure(_case('{"invoice_id": "INV-104", "total": 149.50}'))
        == 1.0
    )
    assert metric.measure(_case('{"invoice_id": "INV-105"}')) == 0.0
    assert "schema_required" in metric.reason

    stricter_task = framelang.TaskSpec(
        name="invoice-json",
        prompt="Return an invoice as JSON.",
        output=framelang.OutputSpec(
            format="json",
            schema={
                "type": "object",
                "required": ["invoice_id", "total", "currency"],
                "properties": {
                    "invoice_id": {"type": "string", "minLength": 1},
                    "total": {"type": "number", "minimum": 0},
                    "currency": {"type": "string"},
                },
                "additionalProperties": False,
            },
        ),
    )
    stricter_metric = FrameLangContractMetric(stricter_task)
    assert metric.__name__ != stricter_metric.__name__


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        FrameLangContractMetric(
            object(),
            threshold=threshold,
            validator_registry=_Registry(_Report(True)),
        )


def test_rejects_registry_without_validate_method():
    with pytest.raises(TypeError, match="validate"):
        FrameLangContractMetric(object(), validator_registry=object())
