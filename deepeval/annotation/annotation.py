from datetime import datetime
from typing import Literal, Optional, Union

from pydantic.alias_generators import to_camel

from deepeval.confident.api import Endpoints, HttpMethods, query_params
from deepeval.annotation.api import (
    APIAnnotation,
    Annotation,
    AnnotationFieldType,
    AnnotationList,
    AnnotationType,
    AnnotationValue,
)
from deepeval.annotation.utils import ApiRequest, a_send, send
from deepeval.confident.types import ApiModel
from deepeval.test_case.llm_test_case import serialize_images_mapping


class _AnnotationUpdate(ApiModel):
    field_type: Optional[AnnotationFieldType] = None
    value: Optional[AnnotationValue] = None
    explanation: Optional[str] = None
    expected_output: Optional[str] = None
    expected_outcome: Optional[str] = None
    images_mapping: Optional[dict] = None


def _send_annotation_request(
    rating: Optional[int],
    trace_uuid: Optional[str],
    span_uuid: Optional[str],
    thread_id: Optional[str],
    expected_output: Optional[str],
    expected_outcome: Optional[str],
    explanation: Optional[str],
    user_id: Optional[str],
    type: Optional[AnnotationType],
    name: Optional[str],
    field_type: Optional[AnnotationFieldType],
    value: Optional[AnnotationValue],
) -> ApiRequest:
    api_annotation = APIAnnotation(
        rating=rating,
        type=type,
        fieldType=field_type,
        value=value,
        traceUuid=trace_uuid,
        spanUuid=span_uuid,
        threadId=thread_id,
        expectedOutput=expected_output,
        expectedOutcome=expected_outcome,
        explanation=explanation,
        userId=user_id,
        name=name,
        imagesMapping=serialize_images_mapping(
            [
                expected_output,
                expected_outcome,
                explanation,
                value if isinstance(value, str) else None,
            ]
        ),
    )
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATIONS_ENDPOINT,
        body=api_annotation.model_dump(
            by_alias=True, exclude_none=True, mode="json"
        ),
    )


def send_annotation(
    rating: Optional[int] = None,
    trace_uuid: Optional[str] = None,
    span_uuid: Optional[str] = None,
    thread_id: Optional[str] = None,
    expected_output: Optional[str] = None,
    expected_outcome: Optional[str] = None,
    explanation: Optional[str] = None,
    user_id: Optional[str] = None,
    type: Optional[AnnotationType] = AnnotationType.THUMBS_RATING,
    name: Optional[str] = None,
    field_type: Optional[AnnotationFieldType] = None,
    value: Optional[AnnotationValue] = None,
) -> str:
    data, _ = send(
        _send_annotation_request(
            rating,
            trace_uuid,
            span_uuid,
            thread_id,
            expected_output,
            expected_outcome,
            explanation,
            user_id,
            type,
            name,
            field_type,
            value,
        )
    )
    return data["id"]


async def a_send_annotation(
    rating: Optional[int] = None,
    trace_uuid: Optional[str] = None,
    span_uuid: Optional[str] = None,
    thread_id: Optional[str] = None,
    expected_output: Optional[str] = None,
    expected_outcome: Optional[str] = None,
    explanation: Optional[str] = None,
    type: Optional[AnnotationType] = AnnotationType.THUMBS_RATING,
    user_id: Optional[str] = None,
    name: Optional[str] = None,
    field_type: Optional[AnnotationFieldType] = None,
    value: Optional[AnnotationValue] = None,
) -> str:
    data, _ = await a_send(
        _send_annotation_request(
            rating,
            trace_uuid,
            span_uuid,
            thread_id,
            expected_output,
            expected_outcome,
            explanation,
            user_id,
            type,
            name,
            field_type,
            value,
        )
    )
    return data["id"]


def _list_annotations_request(
    page: Optional[int],
    page_size: Optional[int],
    start: Optional[Union[datetime, str]],
    end: Optional[Union[datetime, str]],
    sort_by: Optional[Literal["created_at", "rating"]],
    ascending: Optional[bool],
    trace_uuid: Optional[str],
    span_uuid: Optional[str],
    thread_id: Optional[str],
    field_type: Optional[AnnotationFieldType],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_ANNOTATIONS_ENDPOINT,
        params=query_params(
            page=page,
            pageSize=page_size,
            start=start,
            end=end,
            sortBy=to_camel(sort_by) if sort_by else None,
            ascending=ascending,
            traceUuid=trace_uuid,
            spanUuid=span_uuid,
            threadId=thread_id,
            fieldType=(AnnotationFieldType(field_type) if field_type else None),
        ),
    )


def list_annotations(
    page: Optional[int] = None,
    page_size: Optional[int] = None,
    start: Optional[Union[datetime, str]] = None,
    end: Optional[Union[datetime, str]] = None,
    sort_by: Optional[Literal["created_at", "rating"]] = None,
    ascending: Optional[bool] = None,
    trace_uuid: Optional[str] = None,
    span_uuid: Optional[str] = None,
    thread_id: Optional[str] = None,
    field_type: Optional[AnnotationFieldType] = None,
) -> AnnotationList:
    data, _ = send(
        _list_annotations_request(
            page,
            page_size,
            start,
            end,
            sort_by,
            ascending,
            trace_uuid,
            span_uuid,
            thread_id,
            field_type,
        )
    )
    return AnnotationList(**data)


async def a_list_annotations(
    page: Optional[int] = None,
    page_size: Optional[int] = None,
    start: Optional[Union[datetime, str]] = None,
    end: Optional[Union[datetime, str]] = None,
    sort_by: Optional[Literal["created_at", "rating"]] = None,
    ascending: Optional[bool] = None,
    trace_uuid: Optional[str] = None,
    span_uuid: Optional[str] = None,
    thread_id: Optional[str] = None,
    field_type: Optional[AnnotationFieldType] = None,
) -> AnnotationList:
    data, _ = await a_send(
        _list_annotations_request(
            page,
            page_size,
            start,
            end,
            sort_by,
            ascending,
            trace_uuid,
            span_uuid,
            thread_id,
            field_type,
        )
    )
    return AnnotationList(**data)


def _get_annotation_request(annotation_id: str) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_ANNOTATION_ENDPOINT,
        url_params={"annotationId": annotation_id},
    )


def get_annotation(annotation_id: str) -> Annotation:
    data, _ = send(_get_annotation_request(annotation_id))
    return Annotation(**data)


async def a_get_annotation(annotation_id: str) -> Annotation:
    data, _ = await a_send(_get_annotation_request(annotation_id))
    return Annotation(**data)


def _update_annotation_request(
    annotation_id: str,
    field_type: Optional[AnnotationFieldType],
    value: Optional[AnnotationValue],
    explanation: Optional[str],
    expected_output: Optional[str],
    expected_outcome: Optional[str],
) -> ApiRequest:
    update = _AnnotationUpdate(
        field_type=field_type,
        value=value,
        explanation=explanation,
        expected_output=expected_output,
        expected_outcome=expected_outcome,
        images_mapping=serialize_images_mapping(
            [
                explanation,
                expected_output,
                expected_outcome,
                value if isinstance(value, str) else None,
            ]
        ),
    )
    return ApiRequest(
        method=HttpMethods.PUT,
        endpoint=Endpoints.V2_ANNOTATION_ENDPOINT,
        url_params={"annotationId": annotation_id},
        body=update.model_dump(by_alias=True, exclude_none=True, mode="json"),
    )


def update_annotation(
    annotation_id: str,
    field_type: Optional[AnnotationFieldType] = None,
    value: Optional[AnnotationValue] = None,
    explanation: Optional[str] = None,
    expected_output: Optional[str] = None,
    expected_outcome: Optional[str] = None,
) -> str:
    data, _ = send(
        _update_annotation_request(
            annotation_id,
            field_type,
            value,
            explanation,
            expected_output,
            expected_outcome,
        )
    )
    return data["id"]


async def a_update_annotation(
    annotation_id: str,
    field_type: Optional[AnnotationFieldType] = None,
    value: Optional[AnnotationValue] = None,
    explanation: Optional[str] = None,
    expected_output: Optional[str] = None,
    expected_outcome: Optional[str] = None,
) -> str:
    data, _ = await a_send(
        _update_annotation_request(
            annotation_id,
            field_type,
            value,
            explanation,
            expected_output,
            expected_outcome,
        )
    )
    return data["id"]
