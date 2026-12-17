"""ConversationalGEval without ``evaluation_params`` (as in the quickstart)
judges the turns' content and role instead of raising.

These tests run with a stub model, so they need no LLM provider API key.
"""

import asyncio

import pytest

from deepeval.metrics import ConversationalGEval
from deepeval.metrics.conversational_g_eval.schema import ReasonScore, Steps
from deepeval.metrics.g_eval import Rubric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, MultiTurnParams, Turn


class _SchemaStubLLM(DeepEvalBaseLLM):
    """Answers the steps and scoring prompts and records every prompt."""

    def __init__(self):
        self.prompts = []
        super().__init__("stub-llm")

    def load_model(self, *args, **kwargs):
        return None

    def generate(self, prompt, schema=None, *args, **kwargs):
        self.prompts.append(prompt)
        if schema is Steps:
            return Steps(steps=["Check the assistant is professional."])
        if schema is ReasonScore:
            return ReasonScore(reason="Professional throughout.", score=9)
        raise AssertionError(f"unexpected schema requested: {schema}")

    async def a_generate(self, prompt, schema=None, *args, **kwargs):
        return self.generate(prompt, schema=schema, *args, **kwargs)

    def get_model_name(self, *args, **kwargs) -> str:
        return "stub-llm"


def _test_case() -> ConversationalTestCase:
    return ConversationalTestCase(
        turns=[
            Turn(role="user", content="What is DeepEval?"),
            Turn(
                role="assistant",
                content="DeepEval is an open-source LLM eval package.",
            ),
        ]
    )


def test_evaluation_params_default_to_content_and_role():
    metric = ConversationalGEval(
        name="Professionalism",
        criteria="Determine whether the assistant has acted professionally.",
        model=_SchemaStubLLM(),
    )

    assert metric.evaluation_params == [
        MultiTurnParams.CONTENT,
        MultiTurnParams.ROLE,
    ]


def test_reused_evaluation_params_are_copied_for_each_metric():
    params = [MultiTurnParams.CONTENT]
    first = ConversationalGEval(
        name="Professionalism", evaluation_params=params, model=_SchemaStubLLM()
    )
    second = ConversationalGEval(
        name="Clarity", evaluation_params=params, model=_SchemaStubLLM()
    )

    assert params == [MultiTurnParams.CONTENT]
    assert first.evaluation_params is not second.evaluation_params
    for metric in (first, second):
        assert metric.evaluation_params is not params
        assert metric.evaluation_params == [
            MultiTurnParams.CONTENT,
            MultiTurnParams.ROLE,
        ]


def test_tuple_evaluation_params_are_copied_to_a_list():
    metric = ConversationalGEval(
        name="Professionalism",
        evaluation_params=(MultiTurnParams.ROLE,),
        model=_SchemaStubLLM(),
    )

    assert metric.evaluation_params == [
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
    ]


@pytest.mark.parametrize("async_mode", [False, True])
def test_measure_without_evaluation_params(async_mode):
    model = _SchemaStubLLM()
    metric = ConversationalGEval(
        name="Professionalism",
        criteria="Determine whether the assistant has acted professionally.",
        model=model,
        async_mode=async_mode,
    )

    metric.measure(_test_case())

    assert metric.score == pytest.approx(0.9)
    assert metric.reason == "Professional throughout."
    assert "DeepEval is an open-source LLM eval package." in model.prompts[-1]


def test_a_measure_without_evaluation_params():
    metric = ConversationalGEval(
        name="Professionalism",
        criteria="Determine whether the assistant has acted professionally.",
        model=_SchemaStubLLM(),
    )

    asyncio.run(metric.a_measure(_test_case(), _show_indicator=False))

    assert metric.score == pytest.approx(0.9)


class _FakePullApi:
    def __init__(self, response):
        self.response = response

    def send_request(self, *args, **kwargs):
        return self.response, None


def test_failed_pull_leaves_metric_unchanged(monkeypatch):
    from deepeval.metrics.conversational_g_eval import conversational_g_eval

    monkeypatch.setattr(
        conversational_g_eval,
        "Api",
        lambda: _FakePullApi(
            {
                "criteria": "Server criteria.",
                "requiredParameters": ["input", "actualOutput"],
            }
        ),
    )
    metric = ConversationalGEval(name="Professionalism", model=_SchemaStubLLM())

    with pytest.raises(ValueError, match="Unsupported evaluation params"):
        metric.pull()

    assert metric.criteria is None
    with pytest.raises(ValueError):
        metric.measure(_test_case())


@pytest.mark.parametrize(
    "response, error",
    [
        (
            {
                "criteria": "Server criteria.",
                "requiredParameters": ["content"],
                "rubric": [
                    {"scoreRange": [0, 5], "expectedOutcome": "Low."},
                    {"scoreRange": [5, 10], "expectedOutcome": "High."},
                ],
            },
            "Overlapping score ranges",
        ),
        (
            {"requiredParameters": ["content"]},
            r"Either 'criteria' or 'evaluation_steps' must be provided\.",
        ),
    ],
    ids=["invalid-rubric", "missing-criteria-and-steps"],
)
def test_failed_pull_keeps_configured_metric(monkeypatch, response, error):
    from deepeval.metrics.conversational_g_eval import conversational_g_eval

    monkeypatch.setattr(
        conversational_g_eval, "Api", lambda: _FakePullApi(response)
    )
    metric = ConversationalGEval(
        name="Professionalism",
        criteria="Local criteria.",
        evaluation_steps=["Local step."],
        evaluation_params=[MultiTurnParams.CONTENT, MultiTurnParams.ROLE],
        rubric=[Rubric(score_range=(0, 10), expected_outcome="Local.")],
        model=_SchemaStubLLM(),
    )
    before = (
        metric.criteria,
        metric.evaluation_steps,
        list(metric.evaluation_params),
        metric.rubric,
    )

    with pytest.raises(ValueError, match=error):
        metric.pull()

    assert (
        metric.criteria,
        metric.evaluation_steps,
        list(metric.evaluation_params),
        metric.rubric,
    ) == before


def test_pull_uses_server_params(monkeypatch):
    from deepeval.metrics.conversational_g_eval import conversational_g_eval

    monkeypatch.setattr(
        conversational_g_eval,
        "Api",
        lambda: _FakePullApi(
            {
                "criteria": "Server criteria.",
                "requiredParameters": ["content", "scenario"],
            }
        ),
    )
    metric = ConversationalGEval(name="Professionalism", model=_SchemaStubLLM())

    metric.pull()

    assert metric.criteria == "Server criteria."
    assert metric.evaluation_params == [
        MultiTurnParams.CONTENT,
        MultiTurnParams.SCENARIO,
    ]
