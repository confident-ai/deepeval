import pytest

from deepeval.metrics import JevEval
from deepeval.metrics.jev_eval import Choice, Noul, Score
from deepeval.test_case import SingleTurnParams
from deepeval.test_run.cache import Cache, MetricConfiguration
from tests.test_metrics.system_one_fakes import FakeSystemOneModel


def metric(questions):
    return JevEval(
        name="Answer quality",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        questions=questions,
        system_one_model=FakeSystemOneModel(),
    )


def persisted_configuration(questions):
    return MetricConfiguration.model_validate_json(
        Cache.create_metric_configuration(metric(questions)).model_dump_json()
    )


@pytest.mark.parametrize(
    "before, after",
    [
        ([Noul("Correct")], [Noul("Contains a citation")]),
        ([Noul("Correct", weight=1)], [Noul("Correct", weight=2)]),
        (
            [Choice("Quality", options={"a": 0, "b": 1})],
            [Choice("Quality", options={"a": 1, "b": 0})],
        ),
        (
            [Choice("Quality", options={"a": 0, "b": 1})],
            [Choice("Quality", options={"b": 1, "a": 0})],
        ),
        (
            [Score("Quality", levels=["bad", "good"])],
            [Score("Quality", levels=["good", "bad"])],
        ),
        (
            [Noul("Correct"), Noul("Concise")],
            [Noul("Concise"), Noul("Correct")],
        ),
    ],
)
def test_changed_question_does_not_reuse_cached_score(before, after):
    assert not Cache.same_metric_configs(
        metric(after), persisted_configuration(before)
    )


def test_same_questions_match_after_json_round_trip():
    questions = [
        Noul("Correct"),
        Choice("Quality", options={"yes": 1, "no": 0, "na": None}),
    ]
    assert Cache.same_metric_configs(
        metric(questions), persisted_configuration(questions)
    )


def test_legacy_cache_without_questions_is_a_miss():
    configuration = Cache.create_metric_configuration(
        metric([Noul("Correct")])
    ).model_dump()
    configuration.pop("questions", None)
    assert not Cache.same_metric_configs(
        metric([Noul("Correct")]),
        MetricConfiguration.model_validate(configuration),
    )
