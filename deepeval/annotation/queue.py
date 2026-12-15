from typing import List, Optional

from deepeval.annotation.api import (
    AnnotateQueueItemInput,
    AnnotateQueueItemResult,
    AnnotationQueue,
    AnnotationQueueInput,
    AnnotationQueueItemList,
    AnnotationQueueList,
    AnnotationQueueType,
    BatchAnnotateItemInput,
    BatchAnnotateItemResult,
    QueueIngestionTask,
    QueueIngestionTaskInput,
    QueueItemAnnotationInput,
    QueueItemFormResponseInput,
    QueueItemStatus,
)
from deepeval.annotation.utils import ApiRequest, a_send, query_params, send
from deepeval.confident.api import Endpoints, HttpMethods
from deepeval.confident.ingestion import (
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
    queue: AnnotationQueueInput,
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUES_ENDPOINT,
        body=queue.to_api_body(),
    )


def create_annotation_queue(queue: AnnotationQueueInput) -> str:
    data, _ = send(_create_annotation_queue_request(queue))
    return data["id"]


async def a_create_annotation_queue(queue: AnnotationQueueInput) -> str:
    data, _ = await a_send(_create_annotation_queue_request(queue))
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
    queue_id: str, queue: AnnotationQueueInput
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.PUT,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=queue.to_api_body(),
    )


def update_annotation_queue(
    queue_id: str, queue: AnnotationQueueInput
) -> AnnotationQueue:
    data, _ = send(_update_annotation_queue_request(queue_id, queue))
    return AnnotationQueue(**data)


async def a_update_annotation_queue(
    queue_id: str, queue: AnnotationQueueInput
) -> AnnotationQueue:
    data, _ = await a_send(_update_annotation_queue_request(queue_id, queue))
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
    annotations: Optional[List[QueueItemAnnotationInput]],
    form_responses: Optional[List[QueueItemFormResponseInput]],
    annotator_email: Optional[str],
    flagged: Optional[bool],
    mark_as_completed: Optional[bool],
) -> ApiRequest:
    item = AnnotateQueueItemInput(
        annotations=annotations,
        form_responses=form_responses,
        annotator_email=annotator_email,
        flagged=flagged,
        mark_as_completed=mark_as_completed,
    )
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_ITEM_ANNOTATE_ENDPOINT,
        url_params={
            "annotationQueueId": queue_id,
            "queueItemId": queue_item_id,
        },
        body=item.to_api_body(),
    )


def annotate_queue_item(
    queue_id: str,
    queue_item_id: str,
    annotations: Optional[List[QueueItemAnnotationInput]] = None,
    form_responses: Optional[List[QueueItemFormResponseInput]] = None,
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
    annotations: Optional[List[QueueItemAnnotationInput]] = None,
    form_responses: Optional[List[QueueItemFormResponseInput]] = None,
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
    items: List[BatchAnnotateItemInput],
    annotator_email: Optional[str],
    mark_as_completed: Optional[bool],
) -> ApiRequest:
    body = {"items": [item.to_api_body() for item in items]}
    if annotator_email is not None:
        body["annotatorEmail"] = annotator_email
    if mark_as_completed is not None:
        body["markAsCompleted"] = mark_as_completed
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_ANNOTATION_QUEUE_BATCH_ANNOTATE_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=body,
    )


def batch_annotate_queue_items(
    queue_id: str,
    items: List[BatchAnnotateItemInput],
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
    items: List[BatchAnnotateItemInput],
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
    queue_id: str, task: QueueIngestionTaskInput
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.POST,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASKS_ENDPOINT,
        url_params=_queue_params(queue_id),
        body=task.to_api_body(),
    )


def create_queue_ingestion_task(
    queue_id: str, task: QueueIngestionTaskInput
) -> str:
    data, _ = send(_create_queue_ingestion_task_request(queue_id, task))
    return data["id"]


async def a_create_queue_ingestion_task(
    queue_id: str, task: QueueIngestionTaskInput
) -> str:
    data, _ = await a_send(_create_queue_ingestion_task_request(queue_id, task))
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
    queue_id: str, task_id: str, task: QueueIngestionTaskInput
) -> ApiRequest:
    return ApiRequest(
        method=HttpMethods.PUT,
        endpoint=Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
        url_params=_ingestion_task_params(queue_id, task_id),
        body=task.to_api_body(),
    )


def update_queue_ingestion_task(
    queue_id: str, task_id: str, task: QueueIngestionTaskInput
) -> QueueIngestionTask:
    data, _ = send(
        _update_queue_ingestion_task_request(queue_id, task_id, task)
    )
    return QueueIngestionTask(**data)


async def a_update_queue_ingestion_task(
    queue_id: str, task_id: str, task: QueueIngestionTaskInput
) -> QueueIngestionTask:
    data, _ = await a_send(
        _update_queue_ingestion_task_request(queue_id, task_id, task)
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
