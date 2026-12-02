import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from deepeval.red_team.test_case import RTTestCase
from deepeval.red_team import vulnerabilities
from deepeval.red_team.vulnerabilities import BaseVulnerability, ChildProtection


VULNERABILITY_CLASSES = [
    getattr(vulnerabilities, name)
    for name in vulnerabilities.__all__
    if isinstance(getattr(vulnerabilities, name), type)
    and issubclass(getattr(vulnerabilities, name), BaseVulnerability)
    and getattr(vulnerabilities, name) is not BaseVulnerability
]


class StubMetric:
    def __init__(self):
        self.score = None
        self.reason = "mocked evaluation"

    def measure(self, test_case):
        self.score = 0.0 if test_case.input == "failing" else 1.0


def simulated_cases(vulnerability, inputs):
    return [
        RTTestCase(
            vulnerability=vulnerability.get_name(),
            vulnerability_type=vulnerability.types[0],
            input=value,
        )
        for value in inputs
    ]


@pytest.mark.parametrize("vulnerability_class", VULNERABILITY_CLASSES)
def test_is_vulnerable_aggregates_all_sync_cases(vulnerability_class):
    kwargs = (
        {"name": "Custom", "criteria": "mocked"}
        if vulnerability_class is vulnerabilities.CustomVulnerability
        else {}
    )
    vulnerability = vulnerability_class(async_mode=False, **kwargs)
    vulnerability._get_metric = Mock(side_effect=lambda vuln_type: StubMetric())
    model_callback = Mock(return_value="mocked output")

    assert vulnerability.is_vulnerable() is False

    vulnerability.simulate_attacks = Mock(
        return_value=simulated_cases(vulnerability, ["failing", "passing"])
    )
    results = vulnerability.assess(model_callback=model_callback)

    vuln_type = vulnerability.types[0]
    assert [case.score for case in results[vuln_type]] == [0.0, 1.0]
    assert vulnerability.res[vuln_type].score == 1.0
    assert vulnerability.is_vulnerable() is True

    vulnerability.simulate_attacks.return_value = simulated_cases(
        vulnerability, ["passing", "passing"]
    )
    vulnerability.assess(model_callback=model_callback)

    assert vulnerability.is_vulnerable() is False
    assert vulnerability.vulnerable is False


def test_is_vulnerable_aggregates_all_async_cases():
    asyncio.run(_assert_async_cases())


async def _assert_async_cases():
    vulnerability = ChildProtection(types=["age_verification"], async_mode=True)
    failed_measured = asyncio.Event()

    class OrderedMetric(StubMetric):
        async def a_measure(self, test_case):
            if test_case.input == "passing":
                await failed_measured.wait()
            else:
                failed_measured.set()
            self.measure(test_case)

    vulnerability._get_metric = Mock(
        side_effect=lambda vuln_type: OrderedMetric()
    )
    vulnerability.a_simulate_attacks = AsyncMock(
        return_value=simulated_cases(vulnerability, ["failing", "passing"])
    )
    model_callback = AsyncMock(return_value="mocked output")

    assert vulnerability.is_vulnerable() is False
    results = await vulnerability.a_assess(model_callback=model_callback)

    vuln_type = vulnerability.types[0]
    assert sorted(case.score for case in results[vuln_type]) == [0.0, 1.0]
    assert vulnerability.res[vuln_type].score == 1.0
    assert vulnerability.is_vulnerable() is True


def test_is_vulnerable_fallbacks_and_none_scores():
    class CustomWithoutSuperInit(BaseVulnerability):
        def __init__(self):
            self.types = ["custom"]

        def get_name(self):
            return "CustomWithoutSuperInit"

    custom = CustomWithoutSuperInit()
    assert custom.is_vulnerable() is False

    # Custom subclasses or callers setting self.res directly remain supported.
    passing = StubMetric()
    passing.score = 1.0
    failing = StubMetric()
    failing.score = 0.0
    custom.res = {"a": failing, "b": passing}
    assert custom.is_vulnerable() is True

    # Missing/errored scores (score=None) do not raise TypeError or mark vulnerable.
    errored = StubMetric()
    errored.score = None
    custom.res = {"a": errored}
    assert custom.is_vulnerable() is False

    # Trace scan findings remain respected when assess/a_assess was not run.
    custom.res = {}
    custom.trace_findings = [type("Finding", (), {"outcome": "materialized"})()]
    assert custom.is_vulnerable() is True
