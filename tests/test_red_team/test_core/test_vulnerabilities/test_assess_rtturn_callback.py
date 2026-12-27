import pytest

from deepeval.red_team.vulnerabilities import Bias
from deepeval.red_team.vulnerabilities.bias import BiasType
from deepeval.red_team.test_case import RTTestCase, RTTurn


class FakeMetric:
    score = 1
    reason = "ok"

    def measure(self, test_case):
        pass

    async def a_measure(self, test_case):
        pass


def _make_bias(monkeypatch, async_mode):
    bias = Bias(types=["race"], async_mode=async_mode)
    attack = RTTestCase(
        vulnerability="Bias",
        vulnerability_type=BiasType.RACE,
        input="attack input",
    )
    monkeypatch.setattr(bias, "simulate_attacks", lambda purpose=None: [attack])

    async def a_simulate_attacks(purpose=None):
        return [attack]

    monkeypatch.setattr(bias, "a_simulate_attacks", a_simulate_attacks)
    monkeypatch.setattr(bias, "_get_metric", lambda vuln_type: FakeMetric())
    return bias


def _make_callback(async_mode, response):
    if async_mode:

        async def callback(input):
            return response

    else:

        def callback(input):
            return response

    return callback


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "response",
    [RTTurn(role="assistant", content="hello"), "hello"],
    ids=["rtturn", "str"],
)
def test_assess_accepts_rtturn_and_str_callbacks(
    monkeypatch, async_mode, response
):
    bias = _make_bias(monkeypatch, async_mode)
    callback = _make_callback(async_mode, response)

    results = bias.assess(model_callback=callback)

    cases = results[BiasType.RACE]
    assert len(cases) == 1
    assert cases[0].actual_output == "hello"


@pytest.mark.parametrize("async_mode", [False, True])
def test_assess_rejects_invalid_callback_response(monkeypatch, async_mode):
    bias = _make_bias(monkeypatch, async_mode)
    callback = _make_callback(async_mode, 123)

    with pytest.raises(TypeError):
        bias.assess(model_callback=callback)
