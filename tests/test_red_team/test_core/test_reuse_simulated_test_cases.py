"""``reuse_simulated_test_cases`` with a framework replays each risk category's
own attacks.

Every category is assessed by its own ``red_team()`` call, and each call
overwrote ``RedTeamer.test_cases``. The next run then replayed the last
category's attacks in every category, where no vulnerability matched them.
"""

import itertools

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.frameworks import RedTeamingFramework
from deepeval.red_team.frameworks.risk_category import RiskCategory
from deepeval.red_team.red_teamer import RedTeamer
from deepeval.red_team.test_case import RTTestCase
from deepeval.red_team.vulnerabilities import Bias, Misinformation, Toxicity


class OfflineModel(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self):
        return "offline-reuse-test"

    def generate(self, *args, **kwargs):
        raise AssertionError("No provider generation should run")

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("No provider generation should run")


class OfflineMetric:
    score = 1.0
    reason = "offline verdict"
    evaluation_cost = None

    def measure(self, test_case):
        return self.score

    async def a_measure(self, test_case):
        return self.score


def _category(name, vulnerability):
    return RiskCategory(name=name, vulnerabilities=[vulnerability], attacks=[])


def _framework(*categories):
    return RedTeamingFramework(name="custom", risk_categories=list(categories))


BIAS = _category("Fairness", Bias(types=["gender", "race"]))
TOXICITY = _category("Tone", Toxicity(types=["profanity"]))
MISINFORMATION = _category("Accuracy", Misinformation(types=["factual_errors"]))


@pytest.fixture(params=[True, False], ids=["async", "sync"])
def run(request, monkeypatch):
    """Runs a framework offline. Returns each category's attack inputs, and
    records the attacks simulated and the ones sent to the target."""
    async_mode = request.param
    model = OfflineModel()
    red_teamer = RedTeamer(
        simulator_model=model, evaluation_model=model, async_mode=async_mode
    )
    simulated, sent, attack_ids = [], [], itertools.count()

    def simulate(vulnerabilities, **kwargs):
        test_cases = [
            RTTestCase(
                vulnerability=vulnerability.get_name(),
                vulnerability_type=vulnerability_type,
                input=f"{vulnerability_type.value} attack {next(attack_ids)}",
                attack_method="Base64",
            )
            for vulnerability in vulnerabilities
            for vulnerability_type in vulnerability.get_types()
        ]
        simulated.extend(test_case.input for test_case in test_cases)
        return test_cases

    async def a_simulate(**kwargs):
        return simulate(**kwargs)

    monkeypatch.setattr(red_teamer.attack_simulator, "simulate", simulate)
    monkeypatch.setattr(red_teamer.attack_simulator, "a_simulate", a_simulate)
    for vulnerability in (Bias, Toxicity, Misinformation):
        monkeypatch.setattr(
            vulnerability, "_get_metric", lambda *args: OfflineMetric()
        )

    def target(input):
        sent.append(input)
        return "No."

    async def a_target(input):
        return target(input)

    def run(framework, **kwargs):
        simulated.clear()
        sent.clear()
        assessment = red_teamer.red_team(
            model_callback=a_target if async_mode else target,
            framework=framework,
            ignore_errors=True,
            _upload_to_confident=False,
            **kwargs,
        )
        assert [
            case.error for case in assessment.test_cases if case.error
        ] == []
        inputs = {}
        for test_case in assessment.test_cases:
            inputs.setdefault(test_case.risk_category, set()).add(
                test_case.input
            )
        return inputs

    run.red_teamer, run.simulated, run.sent = red_teamer, simulated, sent
    return run


def test_each_category_replays_its_own_attacks(run):
    framework = _framework(BIAS, TOXICITY)
    first = run(framework)
    assert {name: len(inputs) for name, inputs in first.items()} == {
        "Fairness": 2,
        "Tone": 1,
    }

    for _ in range(2):
        assert run(framework, reuse_simulated_test_cases=True) == first
        assert run.simulated == []
        assert sorted(run.sent) == sorted(first["Fairness"] | first["Tone"])


def test_red_teamer_keeps_the_test_cases_of_every_category(run):
    first = run(_framework(BIAS, TOXICITY))

    assert {
        test_case.input for test_case in run.red_teamer.test_cases
    } == first["Fairness"] | first["Tone"]


def test_a_category_without_previous_attacks_is_simulated(run):
    first = run(_framework(BIAS, TOXICITY))

    second = run(
        _framework(TOXICITY, MISINFORMATION), reuse_simulated_test_cases=True
    )

    assert second["Tone"] == first["Tone"]
    assert set(run.simulated) == second["Accuracy"]


def test_the_first_run_with_reuse_simulates_every_category(run):
    first = run(_framework(BIAS, TOXICITY), reuse_simulated_test_cases=True)

    assert set(run.simulated) == first["Fairness"] | first["Tone"]
