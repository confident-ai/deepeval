from datetime import datetime, timezone

import pytest

import deepeval.annotation as annotation
from deepeval.annotation import (
    AnnotationFieldType,
    AnnotationQueueInput,
    AnnotationQueueType,
    AnnotationType,
    BatchAnnotateItemInput,
    Filter,
    FilterGroup,
    FilterSet,
    IngestionDataModel,
    QueueIngestionTaskInput,
    QueueItemAnnotationInput,
    QueueItemFormResponseInput,
    QueueItemStatus,
)
from deepeval.test_case import MLLMImage
from tests.test_core.helpers import install_fake_api

TRACE_UUID = "3f9c2a1e-5b7d-4c8e-9f01-2a3b4c5d6e7f"
QUEUE = "/v2/annotation-queues/q1"
USER = {"id": "u1", "email": "ana@example.com", "name": "Ana", "image": None}
ANNOTATION = {
    "id": "a1",
    "fieldType": "THUMBS_RATING",
    "value": True,
    "name": "Helpfulness",
    "explanation": "Cited the right source.",
    "expectedOutcome": None,
    "expectedOutput": None,
    "createdAt": "2026-12-01T10:00:00.000Z",
    "user": USER,
    "traceUuid": TRACE_UUID,
    "spanUuid": None,
    "threadId": None,
    "testCaseId": None,
}
QUEUE_DATA = {
    "id": "q1",
    "name": "Support review",
    "type": "THREAD",
    "createdAt": "2026-12-01T10:00:00.000Z",
    "updatedAt": "2026-12-01T10:00:00.000Z",
    "formId": None,
    "tags": ["support"],
    "totalItems": 10,
    "completedItems": 4,
    "pendingItems": 6,
    "completionPercentage": 40,
    "assignedItems": 6,
    "assignmentBreakdown": {"ana@example.com": 6},
}
INGESTION_TASK = {
    "id": "t1",
    "annotationQueueId": "q1",
    "name": "Production threads",
    "description": None,
    "enabled": False,
    "sampleRate": 1,
    "dataModel": "THREAD",
    "filters": None,
    "spanType": None,
    "maxItems": 50,
    "assignmentStrategy": "RANDOM",
    "reviewers": [USER],
    "createdAt": "2026-12-01T10:00:00.000Z",
    "updatedAt": "2026-12-01T10:00:00.000Z",
}


@pytest.fixture
def server(monkeypatch):
    return install_fake_api(monkeypatch)


class TestSendAnnotation:
    def test_sends_the_name_and_the_images_its_text_references(self, server):
        server.route("POST", "/v1/annotations", None)
        image = MLLMImage(url="https://example.com/cat.png")

        annotation.send_annotation(
            rating=1,
            trace_uuid=TRACE_UUID,
            expected_output=f"A photo of {image}",
            name="Helpfulness",
        )

        body = server.calls[-1]["json"]
        assert body["name"] == "Helpfulness"
        assert body["rating"] == 1
        assert body["type"] == "THUMBS_RATING"
        assert list(body["imagesMapping"]) == [image._id]

    def test_sends_no_name_or_images_when_none_are_given(self, server):
        server.route("POST", "/v1/annotations", None)

        annotation.send_annotation(rating=1, trace_uuid=TRACE_UUID)

        assert server.calls[-1]["json"] == {
            "rating": 1,
            "traceUuid": TRACE_UUID,
            "type": "THUMBS_RATING",
        }


class TestAnnotations:
    def test_list_encodes_every_filter_as_a_query_string(self, server):
        server.route(
            "GET",
            "/v2/annotations",
            {
                "annotations": [ANNOTATION],
                "totalAnnotations": 1,
                "page": 2,
                "pageSize": 10,
            },
        )

        result = annotation.list_annotations(
            page=2,
            page_size=10,
            start=datetime(2026, 12, 1, tzinfo=timezone.utc),
            ascending=False,
            trace_uuid=TRACE_UUID,
            field_type=AnnotationFieldType.THUMBS_RATING,
        )

        assert server.calls[-1]["params"] == {
            "page": "2",
            "pageSize": "10",
            "start": "2026-12-01T00:00:00+00:00",
            "ascending": "false",
            "traceUuid": TRACE_UUID,
            "fieldType": "THUMBS_RATING",
        }
        assert result.total_annotations == 1
        assert result.annotations[0].value is True

    def test_list_sends_no_query_when_no_filter_is_given(self, server):
        server.route(
            "GET",
            "/v2/annotations",
            {
                "annotations": [],
                "totalAnnotations": 0,
                "page": 1,
                "pageSize": 25,
            },
        )

        annotation.list_annotations()

        assert server.calls[-1]["params"] is None

    def test_get_returns_the_annotation_with_who_left_it(self, server):
        server.route("GET", "/v2/annotations/a1", ANNOTATION)

        result = annotation.get_annotation("a1")

        assert result.field_type == AnnotationFieldType.THUMBS_RATING
        assert result.value is True
        assert result.user.email == "ana@example.com"
        assert result.trace_uuid == TRACE_UUID

    def test_update_sends_only_the_given_fields(self, server):
        server.route("PUT", "/v2/annotations/a1", {"id": "a1"})

        updated_id = annotation.update_annotation(
            "a1",
            field_type=AnnotationFieldType.MULTIPLE_CHOICE,
            value=["clear", "polite"],
        )

        assert updated_id == "a1"
        assert server.calls[-1]["json"] == {
            "fieldType": "MULTIPLE_CHOICE",
            "value": ["clear", "polite"],
        }

    def test_update_sends_the_images_a_text_value_references(self, server):
        server.route("PUT", "/v2/annotations/a1", {"id": "a1"})
        image = MLLMImage(url="https://example.com/dog.png")

        annotation.update_annotation(
            "a1",
            field_type=AnnotationFieldType.TEXT,
            value=f"Matches {image}",
        )

        assert list(server.calls[-1]["json"]["imagesMapping"]) == [image._id]


class TestAnnotationQueues:
    def test_list_filters_by_type_and_search_term(self, server):
        server.route(
            "GET",
            "/v2/annotation-queues",
            {
                "annotationQueues": [QUEUE_DATA],
                "totalAnnotationQueues": 1,
                "page": 1,
                "pageSize": 25,
            },
        )

        result = annotation.list_annotation_queues(
            type=AnnotationQueueType.THREAD, search_term="support"
        )

        assert server.calls[-1]["params"] == {
            "type": "THREAD",
            "searchTerm": "support",
        }
        assert result.annotation_queues[0].completion_percentage == 40

    def test_create_returns_the_new_queue_id(self, server):
        server.route("POST", "/v2/annotation-queues", {"id": "q1"})

        queue_id = annotation.create_annotation_queue(
            AnnotationQueueInput(
                name="Support review",
                type=AnnotationQueueType.THREAD,
                tags=["support"],
            )
        )

        assert queue_id == "q1"
        assert server.calls[-1]["json"] == {
            "name": "Support review",
            "type": "THREAD",
            "tags": ["support"],
        }

    def test_update_sends_a_null_form_id_to_detach_the_form(self, server):
        server.route("PUT", QUEUE, QUEUE_DATA)

        queue = annotation.update_annotation_queue(
            "q1", AnnotationQueueInput(form_id=None)
        )

        assert server.calls[-1]["json"] == {"formId": None}
        assert queue.assignment_breakdown == {"ana@example.com": 6}

    def test_get_and_delete_address_the_queue_by_id(self, server):
        server.route("GET", QUEUE, QUEUE_DATA)
        server.route("DELETE", QUEUE, {"id": "q1"})

        assert annotation.get_annotation_queue("q1").name == "Support review"
        annotation.delete_annotation_queue("q1")

        assert [(c["method"], c["path"]) for c in server.calls] == [
            ("GET", QUEUE),
            ("DELETE", QUEUE),
        ]


class TestQueueItems:
    def test_list_filters_by_status(self, server):
        server.route(
            "GET",
            f"{QUEUE}/items",
            {
                "items": [
                    {
                        "id": "i1",
                        "traceUuid": TRACE_UUID,
                        "spanUuid": None,
                        "threadId": None,
                        "testCaseId": None,
                        "testRunId": None,
                        "addedAt": "2026-12-01T10:00:00.000Z",
                        "status": "IN_PROGRESS",
                        "assignedToEmail": None,
                    }
                ],
                "totalAnnotationQueueItems": 1,
                "page": 1,
                "pageSize": 25,
            },
        )

        result = annotation.list_queue_items(
            "q1", status=QueueItemStatus.IN_PROGRESS
        )

        assert server.calls[-1]["params"] == {"status": "IN_PROGRESS"}
        assert result.items[0].status == QueueItemStatus.IN_PROGRESS

    def test_add_sends_the_one_list_given(self, server):
        server.route("POST", f"{QUEUE}/items", {"ids": ["i1", "i2"]})

        ids = annotation.add_queue_items(
            "q1", span_uuids=["s1", "s2"], assigned_to_email="ana@example.com"
        )

        assert ids == ["i1", "i2"]
        assert server.calls[-1]["json"] == {
            "spanUuids": ["s1", "s2"],
            "assignedToEmail": "ana@example.com",
        }

    @pytest.mark.parametrize(
        "lists",
        [{}, {"trace_uuids": ["t1"], "thread_ids": ["th1"]}],
        ids=["none", "two"],
    )
    def test_add_rejects_anything_but_exactly_one_list(self, server, lists):
        with pytest.raises(ValueError, match="exactly one"):
            annotation.add_queue_items("q1", **lists)

        assert server.calls == []

    def test_annotate_sends_ratings_and_form_answers_for_one_item(self, server):
        server.route(
            "POST",
            f"{QUEUE}/items/i1/annotate",
            {"annotationIds": ["a1"], "formResponseIds": ["f1"]},
        )

        result = annotation.annotate_queue_item(
            "q1",
            "i1",
            annotations=[
                QueueItemAnnotationInput(
                    value=True,
                    field_type=AnnotationType.THUMBS_RATING,
                    name="Helpfulness",
                )
            ],
            form_responses=[
                QueueItemFormResponseInput(label="Tone", value="polite")
            ],
            annotator_email="ana@example.com",
            mark_as_completed=True,
        )

        assert result.annotation_ids == ["a1"]
        assert server.calls[-1]["json"] == {
            "annotations": [
                {
                    "value": True,
                    "fieldType": "THUMBS_RATING",
                    "name": "Helpfulness",
                }
            ],
            "formResponses": [{"label": "Tone", "value": "polite"}],
            "annotatorEmail": "ana@example.com",
            "markAsCompleted": True,
        }

    def test_batch_annotate_returns_one_result_per_item(self, server):
        server.route(
            "POST",
            f"{QUEUE}/batch-annotate",
            {
                "results": [
                    {
                        "queueItemId": "i1",
                        "success": True,
                        "annotationIds": ["a1"],
                        "formResponseIds": [],
                    },
                    {
                        "queueItemId": "i2",
                        "success": False,
                        "error": "Queue item not found",
                    },
                ]
            },
        )

        results = annotation.batch_annotate_queue_items(
            "q1",
            [
                BatchAnnotateItemInput(
                    queue_item_id="i1",
                    annotations=[
                        QueueItemAnnotationInput(
                            value=4, field_type=AnnotationType.FIVE_STAR_RATING
                        )
                    ],
                ),
                BatchAnnotateItemInput(queue_item_id="i2", flagged=True),
            ],
            mark_as_completed=True,
        )

        assert server.calls[-1]["json"] == {
            "items": [
                {
                    "queueItemId": "i1",
                    "annotations": [
                        {"value": 4, "fieldType": "FIVE_STAR_RATING"}
                    ],
                },
                {"queueItemId": "i2", "flagged": True},
            ],
            "markAsCompleted": True,
        }
        assert [(r.queue_item_id, r.success, r.error) for r in results] == [
            ("i1", True, None),
            ("i2", False, "Queue item not found"),
        ]


class TestQueueIngestionTasks:
    TASKS = f"{QUEUE}/queue-ingestion-tasks"
    TASK = f"{QUEUE}/queue-ingestion-tasks/t1"

    def test_list_filters_by_data_model(self, server):
        server.route(
            "GET",
            self.TASKS,
            {
                "queueIngestionTasks": [
                    {
                        "id": "t1",
                        "name": "Production threads",
                        "enabled": False,
                        "dataModel": "THREAD",
                    }
                ]
            },
        )

        tasks = annotation.list_queue_ingestion_tasks(
            "q1", data_model=IngestionDataModel.THREAD
        )

        assert server.calls[-1]["params"] == {"dataModel": "THREAD"}
        assert tasks[0].data_model == IngestionDataModel.THREAD

    def test_create_sends_only_the_fields_that_were_set(self, server):
        server.route("POST", self.TASKS, {"id": "t1"})

        task_id = annotation.create_queue_ingestion_task(
            "q1",
            QueueIngestionTaskInput(
                name="Production threads",
                data_model=IngestionDataModel.THREAD,
                enabled=False,
                max_items=50,
                filters=FilterSet(
                    operator="AND",
                    groups=[
                        FilterGroup(
                            operator="AND",
                            filters=[
                                Filter(
                                    category="Thread Id",
                                    condition="Is not empty",
                                )
                            ],
                        )
                    ],
                ),
            ),
        )

        assert task_id == "t1"
        assert server.calls[-1]["json"] == {
            "name": "Production threads",
            "enabled": False,
            "dataModel": "THREAD",
            "filters": {
                "operator": "AND",
                "groups": [
                    {
                        "operator": "AND",
                        "filters": [
                            {
                                "category": "Thread Id",
                                "condition": "Is not empty",
                            }
                        ],
                    }
                ],
            },
            "maxItems": 50,
        }

    def test_get_returns_the_task_with_its_queue_and_reviewers(self, server):
        server.route("GET", self.TASK, INGESTION_TASK)

        task = annotation.get_queue_ingestion_task("q1", "t1")

        assert task.annotation_queue_id == "q1"
        assert task.max_items == 50
        assert task.reviewers[0].email == "ana@example.com"

    def test_update_can_move_the_task_to_another_queue(self, server):
        server.route("PUT", self.TASK, INGESTION_TASK)

        annotation.update_queue_ingestion_task(
            "q1", "t1", QueueIngestionTaskInput(new_annotation_queue_id="q2")
        )

        assert server.calls[-1]["json"] == {"newAnnotationQueueId": "q2"}

    def test_delete_addresses_the_task_in_its_queue(self, server):
        server.route("DELETE", self.TASK, {"id": "t1"})

        annotation.delete_queue_ingestion_task("q1", "t1")

        assert server.calls[-1]["path"] == self.TASK


ASYNC_CASES = [
    (
        "send_annotation",
        {"rating": 1, "trace_uuid": TRACE_UUID},
        "POST",
        "/v1/annotations",
        None,
    ),
    (
        "list_annotations",
        {"page": 1},
        "GET",
        "/v2/annotations",
        {"annotations": [], "totalAnnotations": 0, "page": 1, "pageSize": 25},
    ),
    (
        "get_annotation",
        {"annotation_id": "a1"},
        "GET",
        "/v2/annotations/a1",
        ANNOTATION,
    ),
    (
        "update_annotation",
        {"annotation_id": "a1", "explanation": "x"},
        "PUT",
        "/v2/annotations/a1",
        {"id": "a1"},
    ),
    (
        "list_annotation_queues",
        {},
        "GET",
        "/v2/annotation-queues",
        {
            "annotationQueues": [],
            "totalAnnotationQueues": 0,
            "page": 1,
            "pageSize": 25,
        },
    ),
    (
        "create_annotation_queue",
        {"queue": AnnotationQueueInput(name="n")},
        "POST",
        "/v2/annotation-queues",
        {"id": "q1"},
    ),
    ("get_annotation_queue", {"queue_id": "q1"}, "GET", QUEUE, QUEUE_DATA),
    (
        "update_annotation_queue",
        {"queue_id": "q1", "queue": AnnotationQueueInput(name="n")},
        "PUT",
        QUEUE,
        QUEUE_DATA,
    ),
    (
        "delete_annotation_queue",
        {"queue_id": "q1"},
        "DELETE",
        QUEUE,
        {"id": "q1"},
    ),
    (
        "list_queue_items",
        {"queue_id": "q1"},
        "GET",
        f"{QUEUE}/items",
        {
            "items": [],
            "totalAnnotationQueueItems": 0,
            "page": 1,
            "pageSize": 25,
        },
    ),
    (
        "add_queue_items",
        {"queue_id": "q1", "thread_ids": ["th1"]},
        "POST",
        f"{QUEUE}/items",
        {"ids": ["i1"]},
    ),
    (
        "annotate_queue_item",
        {"queue_id": "q1", "queue_item_id": "i1", "flagged": True},
        "POST",
        f"{QUEUE}/items/i1/annotate",
        {"annotationIds": [], "formResponseIds": []},
    ),
    (
        "batch_annotate_queue_items",
        {
            "queue_id": "q1",
            "items": [BatchAnnotateItemInput(queue_item_id="i1")],
        },
        "POST",
        f"{QUEUE}/batch-annotate",
        {"results": []},
    ),
    (
        "list_queue_ingestion_tasks",
        {"queue_id": "q1"},
        "GET",
        f"{QUEUE}/queue-ingestion-tasks",
        {"queueIngestionTasks": []},
    ),
    (
        "create_queue_ingestion_task",
        {
            "queue_id": "q1",
            "task": QueueIngestionTaskInput(name="n", data_model="TRACE"),
        },
        "POST",
        f"{QUEUE}/queue-ingestion-tasks",
        {"id": "t1"},
    ),
    (
        "get_queue_ingestion_task",
        {"queue_id": "q1", "task_id": "t1"},
        "GET",
        f"{QUEUE}/queue-ingestion-tasks/t1",
        INGESTION_TASK,
    ),
    (
        "update_queue_ingestion_task",
        {
            "queue_id": "q1",
            "task_id": "t1",
            "task": QueueIngestionTaskInput(enabled=True),
        },
        "PUT",
        f"{QUEUE}/queue-ingestion-tasks/t1",
        INGESTION_TASK,
    ),
    (
        "delete_queue_ingestion_task",
        {"queue_id": "q1", "task_id": "t1"},
        "DELETE",
        f"{QUEUE}/queue-ingestion-tasks/t1",
        {"id": "t1"},
    ),
]


@pytest.mark.parametrize(
    "name, kwargs, method, path, data",
    ASYNC_CASES,
    ids=[case[0] for case in ASYNC_CASES],
)
async def test_async_variant_sends_the_same_request_as_its_sync_twin(
    server, name, kwargs, method, path, data
):
    server.route(method, path, data)

    sync_result = getattr(annotation, name)(**kwargs)
    async_result = await getattr(annotation, f"a_{name}")(**kwargs)

    sync_call, async_call = server.calls
    assert sync_call == async_call
    assert (sync_call["method"], sync_call["path"]) == (method, path)
    assert async_result == sync_result
