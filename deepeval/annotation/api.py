from pydantic import BaseModel, Field, model_validator
from typing import Any, Dict, List, Optional, Union
from enum import Enum

from deepeval.annotation.utils import serialize_images_mapping
from deepeval.confident.ingestion import (
    IngestionTask,
    IngestionTaskInput,
    UserReference,
)
from deepeval.confident.types import ApiModel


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
    rating: int
    trace_uuid: Optional[str] = Field(None, alias="traceUuid")
    span_uuid: Optional[str] = Field(None, alias="spanUuid")
    thread_id: Optional[str] = Field(None, alias="threadId")
    expected_output: Optional[str] = Field(None, alias="expectedOutput")
    expected_outcome: Optional[str] = Field(None, alias="expectedOutcome")
    explanation: Optional[str] = Field(None)
    type: Optional[AnnotationType] = Field(None, alias="type")
    user_id: Optional[str] = Field(None, alias="userId")
    name: Optional[str] = Field(None)
    images_mapping: Optional[Dict[str, Any]] = Field(
        None, alias="imagesMapping"
    )

    @model_validator(mode="before")
    def validate_input(cls, data):
        if (
            data.get("traceUuid")
            and data.get("spanUuid")
            and data.get("threadId")
        ):
            raise ValueError(
                "Only one of 'traceUuid', 'spanUuid', or 'threadId' should be provided."
            )
        if (
            not data.get("traceUuid")
            and not data.get("spanUuid")
            and not data.get("threadId")
        ):
            raise ValueError(
                "One of 'traceUuid', 'spanUuid', or 'threadId' must be provided."
            )
        if data.get("type") == AnnotationType.FIVE_STAR_RATING and (
            data.get("rating") < 1 or data.get("rating") > 5
        ):
            raise ValueError("Five star rating must be between 1 and 5.")
        if data.get("type") == AnnotationType.THUMBS_RATING and (
            data.get("rating") < 0 or data.get("rating") > 1
        ):
            raise ValueError("Thumbs rating must be either 0 or 1.")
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


class AnnotationQueueInput(ApiModel):
    name: Optional[str] = None
    type: Optional[AnnotationQueueType] = None
    form_id: Optional[str] = None
    tags: Optional[List[str]] = None

    def to_api_body(self) -> dict:
        return self.model_dump(by_alias=True, exclude_unset=True, mode="json")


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


class QueueItemAnnotationInput(ApiModel):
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


class QueueItemFormResponseInput(ApiModel):
    label: str
    value: Optional[Any] = None


class AnnotateQueueItemInput(ApiModel):
    annotations: Optional[List[QueueItemAnnotationInput]] = None
    form_responses: Optional[List[QueueItemFormResponseInput]] = None
    annotator_email: Optional[str] = None
    flagged: Optional[bool] = None
    mark_as_completed: Optional[bool] = None

    def to_api_body(self) -> dict:
        body = self.model_dump(
            by_alias=True,
            exclude_none=True,
            mode="json",
            exclude={"annotations"},
        )
        if self.annotations is not None:
            body["annotations"] = [
                annotation.to_api_body() for annotation in self.annotations
            ]
        return body


class BatchAnnotateItemInput(AnnotateQueueItemInput):
    queue_item_id: str


class AnnotateQueueItemResult(ApiModel):
    annotation_ids: List[str] = []
    form_response_ids: List[str] = []


class BatchAnnotateItemResult(ApiModel):
    queue_item_id: str
    success: bool
    annotation_ids: List[str] = []
    form_response_ids: List[str] = []
    error: Optional[str] = None


class QueueIngestionTaskInput(IngestionTaskInput):
    max_items: Optional[int] = None
    new_annotation_queue_id: Optional[str] = None


class QueueIngestionTask(IngestionTask):
    annotation_queue_id: Optional[str] = None
    max_items: Optional[int] = None
