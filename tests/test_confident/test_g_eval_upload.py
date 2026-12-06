import os
import uuid
import pytest
from bencheval.metrics import GEval, ConversationalGEval
from bencheval.test_case import SingleTurnParams, MultiTurnParams
from bencheval.metrics.g_eval import Rubric
from bencheval.confident.api import Api, HttpMethods, Endpoints
from bencheval.confident.types import ConfidentApiError


def _fetch_all_metrics():
    api = Api()
    data, _ = api.send_request(
        method=HttpMethods.GET,
        endpoint=Endpoints.METRICS_ENDPOINT,
    )
    return data["metrics"]


class TestGEval:

    def test_geval_upload_and_fetch(self):
        metric_name = str(uuid.uuid4())

        metric = GEval(
            name=metric_name,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
                SingleTurnParams.CONTEXT,
                # SingleTurnParams.TOOLS_CALLED,
                SingleTurnParams.RETRIEVAL_CONTEXT,
                SingleTurnParams.METADATA,
                SingleTurnParams.TAGS,
            ],
            criteria="Test whether actual output is relevant to the input given",
            rubric=[
                Rubric(score_range=(0, 5), expected_outcome="Nice"),
                Rubric(score_range=(6, 10), expected_outcome="Not so Nice"),
            ],
        )

        upload_response = metric.upload()
        metric_id = upload_response["id"]

        metrics = _fetch_all_metrics()
        created = next(m for m in metrics if m["id"] == metric_id)

        assert created is not None
        assert created["name"] == metric_name
        assert created["criteria"] == metric.criteria
        assert created["evaluationSteps"] is None
        assert created["multiTurn"] is False

        assert created["rubric"] == [
            {"scoreRange": [0, 5], "expectedOutcome": "Nice"},
            {"scoreRange": [6, 10], "expectedOutcome": "Not so Nice"},
        ]

        assert set(created["requiredParameters"]) == {
            "input",
            "actualOutput",
            "expectedOutput",
            "context",
            # "toolsCalled",
            "retrievalContext",
            "metadata",
            "tags",
        }

        duplicate_metric = GEval(
            name=metric_name,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
            ],
            criteria="Test whether actual output is relevant to the input given",
        )

        with pytest.raises(ConfidentApiError):
            duplicate_metric.upload()

        pulled_metric = GEval(name=metric_name)
        pulled_response = pulled_metric.pull()

        assert pulled_response.id == metric_id
        assert pulled_metric.metric_id == metric_id
        assert pulled_metric.criteria == metric.criteria
        assert pulled_metric.evaluation_steps == metric.evaluation_steps
        assert set(pulled_metric.evaluation_params) == set(
            metric.evaluation_params
        )
        assert pulled_metric.rubric is not None
        assert len(pulled_metric.rubric) == len(metric.rubric)

    def test_geval_pull_rejects_multi_turn_metric(self):
        metric_name = str(uuid.uuid4())

        metric = ConversationalGEval(
            name=metric_name,
            evaluation_params=[MultiTurnParams.SCENARIO],
            criteria="Conversation quality metric",
        )
        metric.upload()

        pulled_metric = GEval(name=metric_name)
        with pytest.raises(ValueError):
            pulled_metric.pull()
