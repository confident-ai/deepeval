from pydantic import BaseModel, Field, model_validator
from typing import Any, Dict, List, Optional, Union
from enum import Enum

from deepeval.test_case.llm_test_case import serialize_images_mapping
from deepeval.confident.api import request_body
from deepeval.confident.ingestion import IngestionTask
from deepeval.confident.types import ApiModel, UserReference


class AnnotationType(str, Enum):
    THUMBS_RATING = "THUMBS_RATING"
    FIVE_STAR_RATING = "FIVE_STAR_RATING"


class AnnotationFieldType(str, Enum):
    TEXT = "TEXT"
    NUMBER = "NUMBER"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    CHOICE = "CHOICE"
    MULTIPLE_CHOICE = "MULTIPLE_CHOICE"
    FIVE_STAR_RATING = "FIVE_STAR_RATING"
    THUMBS_RATING = "THUMBS_RATING"


AnnotationValue = Union[bool, int, float, str, List[str]]


class APIAnnotation(BaseModel):
    """The body of `POST /v2/annotations`.

    `rating` and `type` are the original way to annotate and only describe
    thumbs and five-star ratings; they are turned into `fieldType` and `value`
    and never sent themselves.
    """

    rating: Optional[int] = Field(None, exclude=True)
    type: Optional[AnnotationType] = Field(None, exclude=True)
    field_type: Optional[AnnotationFieldType] = Field(None, alias="fieldType")
    value: Optional[AnnotationValue] = None
    trace_uuid: Optional[str] = Field(None, alias="traceUuid")
    span_uuid: Optional[str] = Field(None, alias="spanUuid")
    thread_id: Optional[str] = Field(None, alias="threadId")
    expected_output: Optional[str] = Field(None, alias="expectedOutput")
    expected_outcome: Optional[str] = Field(None, alias="expectedOutcome")
    explanation: Optional[str] = Field(None)
    user_id: Optional[str] = Field(None, alias="userId")
    name: Optional[str] = Field(None)
    images_mapping: Optional[Dict[str, Any]] = Field(
        None, alias="imagesMapping"
    )

    @model_validator(mode="before")
    def validate_input(cls, data):
        targets = [
            data.get(key) for key in ("traceUuid", "spanUuid", "threadId")
        ]
        if sum(1 for target in targets if target) > 1:
            raise ValueError(
                "Only one of 'traceUuid', 'spanUuid', or 'threadId' should be provided."
            )
        if not any(targets):
            raise ValueError(
                "One of 'traceUuid', 'spanUuid', or 'threadId' must be provided."
            )
        rating, value = data.get("rating"), data.get("value")
        if rating is None and value is None:
            raise ValueError("Either 'rating' or 'value' must be provided.")
        if rating is not None and value is not None:
            raise ValueError(
                "Only one of 'rating' or 'value' should be provided."
            )
        field_type = data.get("fieldType")
        if rating is not None:
            rating_type = AnnotationType(
                data.get("type") or AnnotationType.THUMBS_RATING
            )
            field_type = AnnotationFieldType(rating_type.value)
            value = rating
        if field_type == AnnotationFieldType.FIVE_STAR_RATING and not (
            type(value) is int and 1 <= value <= 5
        ):
            raise ValueError("Five star rating must be between 1 and 5.")
        if field_type == AnnotationFieldType.THUMBS_RATING and not (
            type(value) is bool or (type(value) is int and value in (0, 1))
        ):
            raise ValueError("Thumbs rating must be either 0 or 1.")
        if rating is not None:
            data = {
                **data,
                "fieldType": field_type,
                "value": (
                    bool(rating)
                    if field_type == AnnotationFieldType.THUMBS_RATING
                    else rating
                ),
            }
        if data.get("threadId") and data.get("expectedOutput"):
            raise ValueError("Expected output cannot be provided for threads.")
        if not data.get("threadId") and data.get("expectedOutcome"):
            raise ValueError(
                "Expected outcome cannot be provided for traces or spans."
            )
        return data


class Annotation(ApiModel):
    id: str
    field_type: AnnotationFieldType
    value: Optional[AnnotationValue] = None
    name: Optional[str] = None
    explanation: Optional[str] = None
    expected_outcome: Optional[str] = None
    expected_output: Optional[str] = None
    created_at: Optional[str] = None
    user: Optional[UserReference] = None
    trace_uuid: Optional[str] = None
    span_uuid: Optional[str] = None
    thread_id: Optional[str] = None
    test_case_id: Optional[str] = None


class AnnotationList(ApiModel):
    annotations: List[Annotation]
    total_annotations: int
    page: int
    page_size: int


class AnnotationQueueType(str, Enum):
    TRACE = "TRACE"
    SPAN = "SPAN"
    THREAD = "THREAD"
    GOLDEN = "GOLDEN"
    TEST_CASE = "TEST_CASE"


class QueueItemStatus(str, Enum):
    IN_PROGRESS = "IN_PROGRESS"
    DRAFT = "DRAFT"
    DEFERRED = "DEFERRED"
    COMPLETED = "COMPLETED"


class AnnotationQueueSummary(ApiModel):
    id: str
    name: str
    type: Optional[AnnotationQueueType] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    form_id: Optional[str] = None
    tags: List[str] = []
    total_items: int = 0
    completed_items: int = 0
    pending_items: int = 0
    completion_percentage: int = 0


class AnnotationQueue(AnnotationQueueSummary):
    assigned_items: int = 0
    assignment_breakdown: Dict[str, Any] = {}


class AnnotationQueueList(ApiModel):
    annotation_queues: List[AnnotationQueueSummary]
    total_annotation_queues: int
    page: int
    page_size: int


class AnnotationQueueItem(ApiModel):
    id: str
    trace_uuid: Optional[str] = None
    span_uuid: Optional[str] = None
    thread_id: Optional[str] = None
    test_case_id: Optional[str] = None
    test_run_id: Optional[str] = None
    added_at: Optional[str] = None
    status: QueueItemStatus
    assigned_to_email: Optional[str] = None


class AnnotationQueueItemList(ApiModel):
    items: List[AnnotationQueueItem]
    total_annotation_queue_items: int
    page: int
    page_size: int


class QueueAnnotation(ApiModel):
    """One rating left on a queue item."""

    value: Union[bool, int]
    field_type: Optional[AnnotationType] = None
    name: Optional[str] = None
    explanation: Optional[str] = None
    expected_output: Optional[str] = None
    expected_outcome: Optional[str] = None

    def to_api_body(self) -> dict:
        body = self.model_dump(by_alias=True, exclude_none=True, mode="json")
        images_mapping = serialize_images_mapping(
            [self.explanation, self.expected_output, self.expected_outcome]
        )
        if images_mapping is not None:
            body["imagesMapping"] = images_mapping
        return body


class FormResponse(ApiModel):
    """An answer to one question of a queue's annotation form."""

    label: str
    value: Optional[Any] = None


class QueueItemAnnotation(ApiModel):
    """Everything recorded for one queue item in a batch annotate call."""

    queue_item_id: str
    annotations: Optional[List[QueueAnnotation]] = None
    form_responses: Optional[List[FormResponse]] = None
    annotator_email: Optional[str] = None
    flagged: Optional[bool] = None
    mark_as_completed: Optional[bool] = None

    def to_api_body(self) -> dict:
        return request_body(
            queue_item_id=self.queue_item_id,
            annotations=(
                [annotation.to_api_body() for annotation in self.annotations]
                if self.annotations is not None
                else None
            ),
            form_responses=self.form_responses,
            annotator_email=self.annotator_email,
            flagged=self.flagged,
            mark_as_completed=self.mark_as_completed,
        )


class AnnotateQueueItemResult(ApiModel):
    annotation_ids: List[str] = []
    form_response_ids: List[str] = []


class BatchAnnotateItemResult(ApiModel):
    queue_item_id: str
    success: bool
    annotation_ids: List[str] = []
    form_response_ids: List[str] = []
    error: Optional[str] = None


class QueueIngestionTask(IngestionTask):
    annotation_queue_id: Optional[str] = None
    max_items: Optional[int] = None
