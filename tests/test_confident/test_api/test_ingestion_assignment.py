import pytest

import deepeval.annotation as annotation
from deepeval.dataset import EvaluationDataset
from tests.test_confident.test_api.helpers import install_fake_api


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, {}),
        ({"reviewers": []}, {"reviewerEmails": []}),
        (
            {"reviewers": [{"id": "u1", "email": "ana@example.com"}]},
            {"reviewerEmails": ["ana@example.com"]},
        ),
    ],
)
def test_reusing_assignment_config_only_sends_returned_reviewers(
    monkeypatch, fields, expected
):
    server = install_fake_api(monkeypatch)
    path = "/v2/datasets/d1/dataset-ingestion-tasks/t1"
    task_data = {
        "id": "t1",
        "name": "Production",
        "enabled": True,
        "dataModel": "TRACE",
        "assignmentStrategy": "RANDOM",
        **fields,
    }
    server.route("GET", path, task_data)
    server.route("PUT", path, task_data)
    dataset = EvaluationDataset()
    task = dataset.get_ingestion_task("t1", dataset_id="d1")

    dataset.update_ingestion_task(
        "t1", dataset_id="d1", assignment_config=task.assignment_config
    )

    assert server.calls[-1]["json"] == {
        "assignmentStrategy": "RANDOM",
        **expected,
    }


async def test_queue_update_preserves_unspecified_reviewers(monkeypatch):
    server = install_fake_api(monkeypatch)
    path = "/v2/annotation-queues/q1/queue-ingestion-tasks/t1"
    task_data = {
        "id": "t1",
        "name": "Reviews",
        "enabled": True,
        "dataModel": "TRACE",
    }
    server.route("GET", path, task_data)
    server.route("PUT", path, task_data)
    task = await annotation.a_get_queue_ingestion_task("q1", "t1")

    await annotation.a_update_queue_ingestion_task(
        "q1", "t1", enabled=False, assignment_config=task.assignment_config
    )

    assert server.calls[-1]["json"] == {"enabled": False}
