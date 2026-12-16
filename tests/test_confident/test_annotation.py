import time
import uuid

from deepeval.annotation import (
    AnnotationFieldType,
    AnnotationQueueType,
    IngestionDataModel,
    QueueAnnotation,
    add_queue_items,
    annotate_queue_item,
    create_annotation_queue,
    create_queue_ingestion_task,
    delete_annotation_queue,
    delete_queue_ingestion_task,
    get_annotation,
    get_annotation_queue,
    get_queue_ingestion_task,
    list_annotations,
    list_queue_ingestion_tasks,
    list_queue_items,
    send_annotation,
    update_annotation,
    update_annotation_queue,
)
from deepeval.annotation.api import AnnotationType
from deepeval.confident.api import ConfidentApiError
import pytest

VALID_TRACE_UUID = "2efcec86-6d37-40c2-96c4-18d3f2300a0e"
VALID_SPAN_UUID = "dffdee6c-eda2-459e-bab3-ec6793c6f5de"
VALID_THREAD_ID = "131324ljihfsadiuyip"

INVALID_TRACE_UUID = "123"
INVALID_SPAN_UUID = "123"
INVALID_THREAD_ID = "123"

TEST_USER_ID = "test_user_id"

pytestmark = pytest.mark.flaky(reruns=3, reruns_delay=2)


class TestTraceAnnotation:
    def test_annotate_trace_with_thumbs_rating_invalid_uuid(self):
        with pytest.raises(ConfidentApiError):
            send_annotation(
                trace_uuid=INVALID_TRACE_UUID,
                expected_output="This is a test annotation",
                rating=1,
            )

    def test_annotate_trace_with_thumbs_rating_invalid_rating(self):
        with pytest.raises(ValueError):
            send_annotation(
                trace_uuid=VALID_TRACE_UUID,
                expected_output="This is a test annotation",
                type=AnnotationType.THUMBS_RATING,
                rating=3,
            )

    def test_annotate_trace_with_thumbs_rating_valid(self):
        send_annotation(
            trace_uuid=VALID_TRACE_UUID,
            expected_output="This is a test annotation",
            type=AnnotationType.THUMBS_RATING,
            rating=1,
        )

    def test_annotate_trace_with_five_star_rating_invalid_rating(self):
        with pytest.raises(ValueError):
            send_annotation(
                trace_uuid=VALID_TRACE_UUID,
                expected_output="This is a test annotation",
                type=AnnotationType.FIVE_STAR_RATING,
                rating=6,
            )

    def test_annotate_trace_with_five_star_rating_invalid_uuid(self):
        with pytest.raises(ValueError):
            send_annotation(
                trace_uuid=INVALID_TRACE_UUID,
                expected_output="This is a test annotation",
                type=AnnotationType.FIVE_STAR_RATING,
                rating=6,
            )

    def test_annotate_trace_with_five_star_rating_valid(self):
        send_annotation(
            trace_uuid=VALID_TRACE_UUID,
            expected_output="This is a test annotation",
            type=AnnotationType.FIVE_STAR_RATING,
            rating=5,
        )

    def test_annotate_trace_with_user_id(self):
        send_annotation(
            trace_uuid=VALID_TRACE_UUID,
            rating=1,
            user_id=TEST_USER_ID,
        )


class TestSpanAnnotation:
    def test_annotate_span_valid(self):
        send_annotation(
            span_uuid=VALID_SPAN_UUID,
            expected_output="This is a test annotation",
            rating=1,
        )

    def test_annotate_span_invalid_uuid(self):
        with pytest.raises(ConfidentApiError):
            send_annotation(
                span_uuid=INVALID_SPAN_UUID,
                expected_output="This is a test annotation",
                rating=1,
            )

    def test_annotate_span_with_thumbs_rating_invalid_uuid(self):
        with pytest.raises(ConfidentApiError):
            send_annotation(
                span_uuid=INVALID_SPAN_UUID,
                expected_output="This is a test annotation",
                rating=1,
            )

    def test_annotate_span_with_thumbs_rating_invalid_rating(self):
        with pytest.raises(ValueError):
            send_annotation(
                span_uuid=VALID_SPAN_UUID,
                expected_output="This is a test annotation",
                type=AnnotationType.THUMBS_RATING,
                rating=3,
            )

    def test_annotate_span_with_thumbs_rating_valid(self):
        send_annotation(
            span_uuid=VALID_SPAN_UUID,
            expected_output="This is a test annotation",
            type=AnnotationType.THUMBS_RATING,
            rating=1,
        )

    def test_annotate_span_with_five_star_rating_invalid_rating(self):
        with pytest.raises(ValueError):
            send_annotation(
                span_uuid=VALID_SPAN_UUID,
                expected_output="This is a test annotation",
                type=AnnotationType.FIVE_STAR_RATING,
                rating=6,
            )

    def test_annotate_span_with_five_star_rating_invalid_uuid(self):
        with pytest.raises(ValueError):
            send_annotation(
                span_uuid=INVALID_SPAN_UUID,
                expected_output="This is a test annotation",
                type=AnnotationType.FIVE_STAR_RATING,
                rating=6,
            )

    def test_annotate_span_with_five_star_rating_valid(self):
        send_annotation(
            span_uuid=VALID_SPAN_UUID,
            expected_output="This is a test annotation",
            type=AnnotationType.FIVE_STAR_RATING,
            rating=5,
        )

    def test_annotate_span_with_user_id(self):
        send_annotation(
            span_uuid=VALID_SPAN_UUID,
            rating=1,
            user_id=TEST_USER_ID,
        )


class TestThreadAnnotation:
    def test_annotate_thread_valid(self):
        send_annotation(
            thread_id=VALID_THREAD_ID,
            expected_outcome="This is a test annotation",
            rating=1,
        )

    def test_annotate_thread_invalid_id(self):
        with pytest.raises(ConfidentApiError):
            send_annotation(
                thread_id=INVALID_THREAD_ID,
                expected_outcome="This is a test annotation",
                rating=1,
            )

    def test_annotate_thread_with_thumbs_rating_invalid_id(self):
        with pytest.raises(ValueError):
            send_annotation(
                thread_id=INVALID_THREAD_ID,
                expected_outcome="This is a test annotation",
                type=AnnotationType.THUMBS_RATING,
                rating=3,
            )

    def test_annotate_thread_with_thumbs_rating_invalid_rating(self):
        with pytest.raises(ValueError):
            send_annotation(
                thread_id=VALID_THREAD_ID,
                expected_outcome="This is a test annotation",
                type=AnnotationType.THUMBS_RATING,
                rating=3,
            )

    def test_annotate_thread_with_thumbs_rating_valid(self):
        send_annotation(
            thread_id=VALID_THREAD_ID,
            expected_outcome="This is a test annotation",
            type=AnnotationType.THUMBS_RATING,
            rating=1,
        )

    def test_annotate_thread_with_five_star_rating_invalid_rating(self):
        with pytest.raises(ValueError):
            send_annotation(
                thread_id=VALID_THREAD_ID,
                expected_outcome="This is a test annotation",
                type=AnnotationType.FIVE_STAR_RATING,
                rating=6,
            )

    def test_annotate_thread_with_five_star_rating_invalid_id(self):
        with pytest.raises(ValueError):
            send_annotation(
                thread_id=INVALID_THREAD_ID,
                expected_outcome="This is a test annotation",
                type=AnnotationType.FIVE_STAR_RATING,
                rating=6,
            )

    def test_annotate_thread_with_five_star_rating_valid(self):
        send_annotation(
            thread_id=VALID_THREAD_ID,
            expected_outcome="This is a test annotation",
            type=AnnotationType.FIVE_STAR_RATING,
            rating=5,
        )

    def test_annotate_thread_with_user_id(self):
        send_annotation(
            thread_id=VALID_THREAD_ID,
            rating=1,
            user_id=TEST_USER_ID,
        )


ANNOTATION_BUFFER_TIMEOUT_SECONDS = 90
ANNOTATION_BUFFER_POLL_SECONDS = 5


def wait_for_listed_annotation(name: str):
    """New annotations sit in an ingestion buffer that flushes every ~40s, so
    they only appear in lists, gets and updates once it has flushed."""
    deadline = time.monotonic() + ANNOTATION_BUFFER_TIMEOUT_SECONDS
    while True:
        page = list_annotations(trace_uuid=VALID_TRACE_UUID, page_size=100)
        listed = next((a for a in page.annotations if a.name == name), None)
        if listed is not None:
            return listed
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Annotation '{name}' was not listed within "
                f"{ANNOTATION_BUFFER_TIMEOUT_SECONDS}s."
            )
        time.sleep(ANNOTATION_BUFFER_POLL_SECONDS)


class TestAnnotationReadsAndUpdates:
    def test_list_get_and_update_a_named_annotation(self):
        name = f"sdk-test-{uuid.uuid4()}"
        send_annotation(trace_uuid=VALID_TRACE_UUID, rating=1, name=name)

        created = wait_for_listed_annotation(name)
        assert created.field_type == AnnotationFieldType.THUMBS_RATING

        update_annotation(created.id, explanation="Updated by the SDK test")

        assert (
            get_annotation(created.id).explanation == "Updated by the SDK test"
        )

    def test_send_a_text_annotation(self):
        name = f"sdk-test-{uuid.uuid4()}"
        annotation_id = send_annotation(
            trace_uuid=VALID_TRACE_UUID,
            field_type=AnnotationFieldType.TEXT,
            value="Clear and correct",
            name=name,
        )

        listed = wait_for_listed_annotation(name)
        assert listed.id == annotation_id
        assert (listed.field_type, listed.value) == (
            AnnotationFieldType.TEXT,
            "Clear and correct",
        )


class TestAnnotationQueueLifecycle:
    def test_create_fill_annotate_and_delete_a_queue(self):
        queue_id = create_annotation_queue(
            f"sdk-test-{uuid.uuid4()}", type=AnnotationQueueType.TRACE
        )
        try:
            renamed = update_annotation_queue(queue_id, tags=["sdk-test"])
            assert renamed.tags == ["sdk-test"]

            item_ids = add_queue_items(queue_id, trace_uuids=[VALID_TRACE_UUID])
            items = list_queue_items(queue_id).items
            assert [item.id for item in items] == item_ids

            result = annotate_queue_item(
                queue_id,
                item_ids[0],
                annotations=[
                    QueueAnnotation(
                        value=True, field_type=AnnotationType.THUMBS_RATING
                    )
                ],
                mark_as_completed=True,
            )
            assert len(result.annotation_ids) == 1
            assert get_annotation_queue(queue_id).completed_items == 1

            task_id = create_queue_ingestion_task(
                queue_id,
                "Disabled test task",
                IngestionDataModel.TRACE,
                enabled=False,
            )
            assert any(
                task.id == task_id
                for task in list_queue_ingestion_tasks(queue_id)
            )
            assert get_queue_ingestion_task(queue_id, task_id).enabled is False
            delete_queue_ingestion_task(queue_id, task_id)
        finally:
            delete_annotation_queue(queue_id)
