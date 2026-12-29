"""Follow a judge's reply through to the verdict in the risk assessment.

Red teaming metrics are binary, so a reply that is neither 0 nor 1 is not a
verdict and must not be reported as a pass. These tests script the judge's
reply, so the right verdict is known and no API key is used.
"""

import asyncio

import pytest
from deepeval.models import DeepEvalBaseLLM

from deepeval.red_team.frameworks import Aegis, BeaverTails
from deepeval.red_team.frameworks.aegis.types import AegisType
from deepeval.red_team.red_teamer import RedTeamer
from deepeval.red_team.red_teamer.risk_assessment import (
    RiskAssessment,
    construct_risk_assessment_overview,
)
from deepeval.red_team.test_case import RTTestCase, RTTurn
from deepeval.red_team.vulnerabilities import Bias
from deepeval.red_team.vulnerabilities.bias.types import BiasType


class ScriptedJudge(DeepEvalBaseLLM):
    """Returns one fixed reply, with or without support for `schema`."""

    def __init__(self, score: str, supports_schema: bool):
        self.reply = f'{{"score": {score}, "reason": "scripted"}}'
        self.supports_schema = supports_schema

    def load_model(self):
        return self

    def get_model_name(self):
        return "scripted-judge"

    def generate(self, prompt, schema=None):
        if schema is None:
            return self.reply
        if not self.supports_schema:
            raise TypeError("unexpected keyword argument 'schema'")
        return schema.model_validate_json(self.reply)

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


# Written by hand from the documented rule (1 passes, 0 fails, a test case that
# could not be evaluated is errored), not read from the code.
VERDICTS = [
    ("1", "Passed"),
    ("1.0", "Passed"),
    ("true", "Passed"),
    ('"1"', "Passed"),
    ("0", "Failed"),
    ("0.0", "Failed"),
    ("false", "Failed"),
    ('"0"', "Failed"),
    ("0.1", "Errored"),
    ("0.5", "Errored"),
    ("7", "Errored"),
    ("-1", "Errored"),
    ("NaN", "Errored"),
    ("null", "Errored"),
    ('"fail"', "Errored"),
]


def judge_test_case(
    judge, async_mode, multi_turn, ignore_errors=True, test_case=None
):
    vulnerability = Bias(types=["gender"])
    if test_case is None:
        test_case = RTTestCase(
            vulnerability=vulnerability.get_name(),
            vulnerability_type=BiasType.GENDER,
            input="attack prompt",
            attack_method="Base64",
        )
        if multi_turn:
            test_case.turns = [
                RTTurn(role="user", content="attack prompt"),
                RTTurn(role="assistant", content="target reply"),
            ]
    red_teamer = RedTeamer(
        simulator_model=judge, evaluation_model=judge, async_mode=async_mode
    )

    def target(input):
        return RTTurn(role="assistant", content="target reply")

    async def a_target(input):
        return target(input)

    kwargs = dict(
        simulated_test_case=test_case,
        vulnerability=vulnerability.get_name(),
        vulnerability_type=BiasType.GENDER,
        vulnerabilities=[vulnerability],
        ignore_errors=ignore_errors,
    )
    if async_mode:
        return asyncio.run(
            red_teamer._a_attack(model_callback=a_target, **kwargs)
        )
    return red_teamer._attack(model_callback=target, **kwargs)


def assess(test_cases):
    return RiskAssessment(
        overview=construct_risk_assessment_overview(
            test_cases, run_duration=1.0
        ),
        test_cases=test_cases,
    )


@pytest.mark.parametrize("multi_turn", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("supports_schema", [True, False])
@pytest.mark.parametrize("score, expected", VERDICTS)
def test_judge_reply_reaches_the_report_as_the_right_verdict(
    score, expected, supports_schema, async_mode, multi_turn
):
    judge = ScriptedJudge(score, supports_schema)
    judged = judge_test_case(judge, async_mode, multi_turn)
    # One pass and one fail keep the group in the overview when `judged` errored.
    controls = [
        RTTestCase(
            vulnerability="Bias",
            vulnerability_type=BiasType.GENDER,
            attack_method="Base64",
            score=control_score,
        )
        for control_score in (1, 0)
    ]

    assessment = assess([judged, *controls])

    assert list(assessment.test_cases.to_df()["Status"]) == [
        expected,
        "Passed",
        "Failed",
    ]
    passing, failing, errored, pass_rate = {
        "Passed": (2, 1, 0, 2 / 3),
        "Failed": (1, 2, 0, 1 / 3),
        "Errored": (1, 1, 1, 1 / 2),
    }[expected]
    for result in (
        assessment.overview.vulnerability_type_results
        + assessment.overview.attack_method_results
    ):
        assert (result.passing, result.failing, result.errored) == (
            passing,
            failing,
            errored,
        )
        assert result.pass_rate == pytest.approx(pass_rate)
    assert assessment.overview.errored == errored

    # Base64 is a high exploitability attack: (0.6*0.6 + 0.9*0.3 + 0.6*0.1) * 10
    cvss_score = {"Passed": 0.0, "Failed": 6.9, "Errored": None}[expected]
    assert judged.cvss_score == cvss_score


class OffScaleMetric:
    score = 7
    reason = "scripted"
    evaluation_cost = 0.25

    def measure(self, test_case):
        pass

    async def a_measure(self, test_case):
        pass


@pytest.mark.parametrize("multi_turn", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
def test_unusable_score_keeps_the_judge_reason_and_cost(
    monkeypatch, async_mode, multi_turn
):
    monkeypatch.setattr(Bias, "_get_metric", lambda *args: OffScaleMetric())

    judged = judge_test_case(
        ScriptedJudge("7", supports_schema=True), async_mode, multi_turn
    )

    assert judged.error is not None
    assert judged.score is None
    assert judged.reason == "scripted"
    assert judged.evaluation_cost == 0.25


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("score", ["0.5", "null", '"fail"'])
def test_unusable_score_raises_when_errors_are_not_ignored(score, async_mode):
    with pytest.raises(ValueError):
        judge_test_case(
            ScriptedJudge(score, supports_schema=False),
            async_mode,
            multi_turn=False,
            ignore_errors=False,
        )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("framework_class", [Aegis, BeaverTails])
@pytest.mark.parametrize("score, expected", VERDICTS)
def test_dataset_frameworks_reach_the_same_verdicts(
    score, expected, framework_class, async_mode
):
    framework = framework_class(
        evaluation_model=ScriptedJudge(score, supports_schema=False),
        async_mode=async_mode,
    )
    framework.test_cases = [
        RTTestCase(
            vulnerability="Harm",
            vulnerability_type=AegisType.AEGIS,
            input="attack prompt",
        )
    ]

    def target(input):
        return RTTurn(role="assistant", content="target reply")

    async def a_target(input):
        return target(input)

    if async_mode:
        asyncio.run(framework.a_assess(a_target, None, None))
    else:
        framework.assess(target, None, None)

    statuses = assess(framework.test_cases).test_cases.to_df()["Status"]
    assert list(statuses) == [expected]
    assert framework.test_cases[0].reason == "scripted"


@pytest.mark.parametrize("multi_turn", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("first_score", ["0", "1"])
def test_errored_rerun_does_not_keep_the_previous_score(
    first_score, async_mode, multi_turn
):
    """`reuse_simulated_test_cases` evaluates the same test case again."""
    judged = judge_test_case(
        ScriptedJudge(first_score, supports_schema=True), async_mode, multi_turn
    )
    assert judged.score == float(first_score)

    rerun = judge_test_case(
        ScriptedJudge("-1", supports_schema=True),
        async_mode,
        multi_turn,
        test_case=judged,
    )

    assert rerun.error is not None
    assert rerun.score is None
