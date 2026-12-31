from typing import Any, Dict, List, Optional, Union

from deepeval.annotation.api import (
    AnnotateQueueItemResult,
    AnnotationQueue,
    AnnotationQueueItemList,
    AnnotationQueueList,
    AnnotationQueueType,
    BatchAnnotateItemResult,
    FormResponse,
    QueueAnnotation,
    QueueIngestionTask,
    QueueItemAnnotation,
    QueueItemStatus,
)
from deepeval.annotation.utils import ApiRequest, a_send, send
from deepeval.confident.api import (
    Endpoints,
    HttpMethods,
    config_fields,
    query_params,
    request_body,
)
from deepeval.confident.types import UNSET, clearable
from deepeval.confident.ingestion import (
    AssignmentConfig,
    FilterSet,
    IngestionDataModel,
    IngestionTaskSummary,
)


def _queue_params(queue_id: str) -> dict:
    return {"annotationQueueId": queue_id}


def _ingestion_task_params(queue_id: str, task_id: str) -> dict:
    return {"annotationQueueId": queue_id, "queueIngestionTaskId": task_id}


def _list_annotation_queues_request(
    page: Optional[int],
    page_size: Optional[int],
    type: Optional[AnnotationQueueType],
    search_term: Optional[str],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_ANNOTATION_QUEUES_ENDPOINT,
        params=query_params(
            page=page,
            pageSize=page_size,
            type=AnnotationQueueType(type) if type else None,
            searchTerm=search_term,
        ),
    )


def list_annotation_queues(
    page: Optional[int] = None,
    page_size: Optional[int] = None,
    type: Optional[AnnotationQueueType] = None,
    search_term: Optional[str] = None,
) -> AnnotationQueueList:
    data, _ = send(
        _list_annotation_queues_request(page, page_size, type, search_term)
    )
    return AnnotationQueueList(**data)


async def a_list_annotation_queues(
    page: Optional[int] = None,
    page_size: Optional[int] = None,
    type: Optional[AnnotationQueueType] = None,
    search_term: Optional[str] = None,
) -> AnnotationQueueList:
    data, _ = await a_send(
        _list_annotation_queues_request(page, page_size, type, search_term)
    )
    return AnnotationQueueList(**data)


def _create_annotation_queue_request(
    name: str,
    type: Optional[AnnotationQueueType],
    form_id: Optional[str],
    tags: Optional[List[str]],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUES_ENDPOINT,
        body=request_body(name=name, type=type, form_id=form_id, tags=tags),
    )


def create_annotation_queue(
    name: str,
    type: Optional[AnnotationQueueType] = None,
    form_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> str:
    data, _ = send(_create_annotation_queue_request(name, type, form_id, tags))
    return data["id"]


async def a_create_annotation_queue(
    name: str,
    type: Optional[AnnotationQueueType] = None,
    form_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> str:
    data, _ = await a_send(
        _create_annotation_queue_request(name, type, form_id, tags)
    )
    return data["id"]


def _get_annotation_queue_request(queue_id: str) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
        url_params=_queue_params(queue_id),
    )


def get_annotation_queue(queue_id: str) -> AnnotationQueue:
    data, _ = send(_get_annotation_queue_request(queue_id))
    return AnnotationQueue(**data)


async def a_get_annotation_queue(queue_id: str) -> AnnotationQueue:
    data, _ = await a_send(_get_annotation_queue_request(queue_id))
    return AnnotationQueue(**data)


def _update_annotation_queue_request(
    queue_id: str,
    name: Optional[str],
    form_id: Optional[str],
    tags: Optional[List[str]],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.PUT,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=request_body(name=name, form_id=clearable(form_id), tags=tags),
    )


def update_annotation_queue(
    queue_id: str,
    name: Optional[str] = UNSET,
    form_id: Optional[str] = UNSET,
    tags: Optional[List[str]] = UNSET,
) -> AnnotationQueue:
    data, _ = send(
        _update_annotation_queue_request(queue_id, name, form_id, tags)
    )
    return AnnotationQueue(**data)


async def a_update_annotation_queue(
    queue_id: str,
    name: Optional[str] = UNSET,
    form_id: Optional[str] = UNSET,
    tags: Optional[List[str]] = UNSET,
) -> AnnotationQueue:
    data, _ = await a_send(
        _update_annotation_queue_request(queue_id, name, form_id, tags)
    )
    return AnnotationQueue(**data)


def _delete_annotation_queue_request(queue_id: str) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.DELETE,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
        url_params=_queue_params(queue_id),
    )


def delete_annotation_queue(queue_id: str) -> None:
    send(_delete_annotation_queue_request(queue_id))


async def a_delete_annotation_queue(queue_id: str) -> None:
    await a_send(_delete_annotation_queue_request(queue_id))


def _list_queue_items_request(
    queue_id: str,
    page: Optional[int],
    page_size: Optional[int],
    status: Optional[QueueItemStatus],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ITEMS_ENDPOINT,
        url_params=_queue_params(queue_id),
        params=query_params(
            page=page,
            pageSize=page_size,
            status=QueueItemStatus(status) if status else None,
        ),
    )


def list_queue_items(
    queue_id: str,
    page: Optional[int] = None,
    page_size: Optional[int] = None,
    status: Optional[QueueItemStatus] = None,
) -> AnnotationQueueItemList:
    data, _ = send(_list_queue_items_request(queue_id, page, page_size, status))
    return AnnotationQueueItemList(**data)


async def a_list_queue_items(
    queue_id: str,
    page: Optional[int] = None,
    page_size: Optional[int] = None,
    status: Optional[QueueItemStatus] = None,
) -> AnnotationQueueItemList:
    data, _ = await a_send(
        _list_queue_items_request(queue_id, page, page_size, status)
    )
    return AnnotationQueueItemList(**data)


def _add_queue_items_request(
    queue_id: str,
    trace_uuids: Optional[List[str]],
    span_uuids: Optional[List[str]],
    thread_ids: Optional[List[str]],
    assigned_to_email: Optional[str],
) -> ApiRequest:
    item_lists = {
        "traceUuids": trace_uuids,
        "spanUuids": span_uuids,
        "threadIds": thread_ids,
    }
    given = {key: ids for key, ids in item_lists.items() if ids is not None}
    if len(given) != 1:
        raise ValueError(
            "Pass exactly one of trace_uuids, span_uuids or thread_ids."
        )
    body = dict(given)
    if assigned_to_email is not None:
        body["assignedToEmail"] = assigned_to_email
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ITEMS_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=body,
    )


def add_queue_items(
    queue_id: str,
    trace_uuids: Optional[List[str]] = None,
    span_uuids: Optional[List[str]] = None,
    thread_ids: Optional[List[str]] = None,
    assigned_to_email: Optional[str] = None,
) -> List[str]:
    data, _ = send(
        _add_queue_items_request(
            queue_id, trace_uuids, span_uuids, thread_ids, assigned_to_email
        )
    )
    return data["ids"]


async def a_add_queue_items(
    queue_id: str,
    trace_uuids: Optional[List[str]] = None,
    span_uuids: Optional[List[str]] = None,
    thread_ids: Optional[List[str]] = None,
    assigned_to_email: Optional[str] = None,
) -> List[str]:
    data, _ = await a_send(
        _add_queue_items_request(
            queue_id, trace_uuids, span_uuids, thread_ids, assigned_to_email
        )
    )
    return data["ids"]


def _annotate_queue_item_request(
    queue_id: str,
    queue_item_id: str,
    annotations: Optional[List[QueueAnnotation]],
    form_responses: Optional[List[FormResponse]],
    annotator_email: Optional[str],
    flagged: Optional[bool],
    mark_as_completed: Optional[bool],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ITEM_ANNOTATE_ENDPOINT,
        url_params={
            "annotationQueueId": queue_id,
            "queueItemId": queue_item_id,
        },
        body=request_body(
            annotations=(
                [annotation.to_api_body() for annotation in annotations]
                if annotations is not None
                else None
            ),
            form_responses=form_responses,
            annotator_email=annotator_email,
            flagged=flagged,
            mark_as_completed=mark_as_completed,
        ),
    )


def annotate_queue_item(
    queue_id: str,
    queue_item_id: str,
    annotations: Optional[List[QueueAnnotation]] = None,
    form_responses: Optional[List[FormResponse]] = None,
    annotator_email: Optional[str] = None,
    flagged: Optional[bool] = None,
    mark_as_completed: Optional[bool] = None,
) -> AnnotateQueueItemResult:
    data, _ = send(
        _annotate_queue_item_request(
            queue_id,
            queue_item_id,
            annotations,
            form_responses,
            annotator_email,
            flagged,
            mark_as_completed,
        )
    )
    return AnnotateQueueItemResult(**data)


async def a_annotate_queue_item(
    queue_id: str,
    queue_item_id: str,
    annotations: Optional[List[QueueAnnotation]] = None,
    form_responses: Optional[List[FormResponse]] = None,
    annotator_email: Optional[str] = None,
    flagged: Optional[bool] = None,
    mark_as_completed: Optional[bool] = None,
) -> AnnotateQueueItemResult:
    data, _ = await a_send(
        _annotate_queue_item_request(
            queue_id,
            queue_item_id,
            annotations,
            form_responses,
            annotator_email,
            flagged,
            mark_as_completed,
        )
    )
    return AnnotateQueueItemResult(**data)


def _batch_annotate_queue_items_request(
    queue_id: str,
    items: List[QueueItemAnnotation],
    annotator_email: Optional[str],
    mark_as_completed: Optional[bool],
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_BATCH_ANNOTATE_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=request_body(
            items=[item.to_api_body() for item in items],
            annotator_email=annotator_email,
            mark_as_completed=mark_as_completed,
        ),
    )


def batch_annotate_queue_items(
    queue_id: str,
    items: List[QueueItemAnnotation],
    annotator_email: Optional[str] = None,
    mark_as_completed: Optional[bool] = None,
) -> List[BatchAnnotateItemResult]:
    data, _ = send(
        _batch_annotate_queue_items_request(
            queue_id, items, annotator_email, mark_as_completed
        )
    )
    return [BatchAnnotateItemResult(**result) for result in data["results"]]


async def a_batch_annotate_queue_items(
    queue_id: str,
    items: List[QueueItemAnnotation],
    annotator_email: Optional[str] = None,
    mark_as_completed: Optional[bool] = None,
) -> List[BatchAnnotateItemResult]:
    data, _ = await a_send(
        _batch_annotate_queue_items_request(
            queue_id, items, annotator_email, mark_as_completed
        )
    )
    return [BatchAnnotateItemResult(**result) for result in data["results"]]


def _list_queue_ingestion_tasks_request(
    queue_id: str, data_model: Optional[IngestionDataModel]
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASKS_ENDPOINT,
        url_params=_queue_params(queue_id),
        params=query_params(
            dataModel=IngestionDataModel(data_model) if data_model else None
        ),
    )


def list_queue_ingestion_tasks(
    queue_id: str, data_model: Optional[IngestionDataModel] = None
) -> List[IngestionTaskSummary]:
    data, _ = send(_list_queue_ingestion_tasks_request(queue_id, data_model))
    return [
        IngestionTaskSummary(**task) for task in data["queueIngestionTasks"]
    ]


async def a_list_queue_ingestion_tasks(
    queue_id: str, data_model: Optional[IngestionDataModel] = None
) -> List[IngestionTaskSummary]:
    data, _ = await a_send(
        _list_queue_ingestion_tasks_request(queue_id, data_model)
    )
    return [
        IngestionTaskSummary(**task) for task in data["queueIngestionTasks"]
    ]


def _create_queue_ingestion_task_request(
    queue_id: str, body: Dict[str, Any]
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASKS_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=body,
    )


def create_queue_ingestion_task(
    queue_id: str,
    name: str,
    data_model: IngestionDataModel,
    *,
    description: Optional[str] = None,
    enabled: Optional[bool] = None,
    sample_rate: Optional[float] = None,
    filters: Optional[Union[FilterSet, Dict[str, Any]]] = None,
    span_type: Optional[str] = None,
    max_items: Optional[int] = None,
    assignment_config: Optional[AssignmentConfig] = None,
) -> str:
    body = request_body(
        name=name,
        data_model=data_model,
        description=description,
        enabled=enabled,
        sample_rate=sample_rate,
        filters=filters,
        span_type=span_type,
        max_items=max_items,
        **config_fields(assignment_config),
    )
    data, _ = send(_create_queue_ingestion_task_request(queue_id, body))
    return data["id"]


async def a_create_queue_ingestion_task(
    queue_id: str,
    name: str,
    data_model: IngestionDataModel,
    *,
    description: Optional[str] = None,
    enabled: Optional[bool] = None,
    sample_rate: Optional[float] = None,
    filters: Optional[Union[FilterSet, Dict[str, Any]]] = None,
    span_type: Optional[str] = None,
    max_items: Optional[int] = None,
    assignment_config: Optional[AssignmentConfig] = None,
) -> str:
    body = request_body(
        name=name,
        data_model=data_model,
        description=description,
        enabled=enabled,
        sample_rate=sample_rate,
        filters=filters,
        span_type=span_type,
        max_items=max_items,
        **config_fields(assignment_config),
    )
    data, _ = await a_send(_create_queue_ingestion_task_request(queue_id, body))
    return data["id"]


def _get_queue_ingestion_task_request(
    queue_id: str, task_id: str
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.GET,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
        url_params=_ingestion_task_params(queue_id, task_id),
    )


def get_queue_ingestion_task(queue_id: str, task_id: str) -> QueueIngestionTask:
    data, _ = send(_get_queue_ingestion_task_request(queue_id, task_id))
    return QueueIngestionTask(**data)


async def a_get_queue_ingestion_task(
    queue_id: str, task_id: str
) -> QueueIngestionTask:
    data, _ = await a_send(_get_queue_ingestion_task_request(queue_id, task_id))
    return QueueIngestionTask(**data)


def _update_queue_ingestion_task_request(
    queue_id: str, task_id: str, body: Dict[str, Any]
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.PUT,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
        url_params=_ingestion_task_params(queue_id, task_id),
        body=body,
    )


def update_queue_ingestion_task(
    queue_id: str,
    task_id: str,
    *,
    name: Optional[str] = UNSET,
    data_model: Optional[IngestionDataModel] = UNSET,
    description: Optional[str] = UNSET,
    enabled: Optional[bool] = UNSET,
    sample_rate: Optional[float] = UNSET,
    filters: Optional[Union[FilterSet, Dict[str, Any]]] = UNSET,
    span_type: Optional[str] = UNSET,
    max_items: Optional[int] = UNSET,
    assignment_config: Optional[AssignmentConfig] = UNSET,
    move_to_queue_id: Optional[str] = UNSET,
) -> QueueIngestionTask:
    body = request_body(
        name=name,
        data_model=data_model,
        description=clearable(description),
        enabled=enabled,
        sample_rate=sample_rate,
        filters=filters,
        span_type=clearable(span_type),
        max_items=clearable(max_items),
        **config_fields(assignment_config),
        new_annotation_queue_id=clearable(move_to_queue_id),
    )
    data, _ = send(
        _update_queue_ingestion_task_request(queue_id, task_id, body)
    )
    return QueueIngestionTask(**data)


async def a_update_queue_ingestion_task(
    queue_id: str,
    task_id: str,
    *,
    name: Optional[str] = UNSET,
    data_model: Optional[IngestionDataModel] = UNSET,
    description: Optional[str] = UNSET,
    enabled: Optional[bool] = UNSET,
    sample_rate: Optional[float] = UNSET,
    filters: Optional[Union[FilterSet, Dict[str, Any]]] = UNSET,
    span_type: Optional[str] = UNSET,
    max_items: Optional[int] = UNSET,
    assignment_config: Optional[AssignmentConfig] = UNSET,
    move_to_queue_id: Optional[str] = UNSET,
) -> QueueIngestionTask:
    body = request_body(
        name=name,
        data_model=data_model,
        description=clearable(description),
        enabled=enabled,
        sample_rate=sample_rate,
        filters=filters,
        span_type=clearable(span_type),
        max_items=clearable(max_items),
        **config_fields(assignment_config),
        new_annotation_queue_id=clearable(move_to_queue_id),
    )
    data, _ = await a_send(
        _update_queue_ingestion_task_request(queue_id, task_id, body)
    )
    return QueueIngestionTask(**data)


def _delete_queue_ingestion_task_request(
    queue_id: str, task_id: str
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.DELETE,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
        url_params=_ingestion_task_params(queue_id, task_id),
    )


def delete_queue_ingestion_task(queue_id: str, task_id: str) -> None:
    send(_delete_queue_ingestion_task_request(queue_id, task_id))


async def a_delete_queue_ingestion_task(queue_id: str, task_id: str) -> None:
    await a_send(_delete_queue_ingestion_task_request(queue_id, task_id))
