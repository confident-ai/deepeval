from bencheval.confident.api import Api, Endpoints, HttpMethods
from bencheval.tracing.offline_evals.api import EvaluateTraceRequestBody


def evaluate_trace(
    trace_uuid: str, metric_collection: str, overwrite_metrics: bool = False
):
    api = Api()

    evaluate_trace_request_body = EvaluateTraceRequestBody(
        metricCollection=metric_collection, overwriteMetrics=overwrite_metrics
    )
    try:
        body = evaluate_trace_request_body.model_dump(
            by_alias=True,
            exclude_none=True,
        )
    except AttributeError:
        # Pydantic version below 2.0
        body = evaluate_trace_request_body.dict(
            by_alias=True, exclude_none=True
        )

    api.send_request(
        method=HttpMethods.POST,
        endpoint=Endpoints.EVALUATE_TRACE_ENDPOINT,
        body=body,
        url_params={"traceUuid": trace_uuid},
    )


async def a_evaluate_trace(
    trace_uuid: str, metric_collection: str, overwrite_metrics: bool = False
):
    api = Api()

    evaluate_trace_request_body = EvaluateTraceRequestBody(
        metricCollection=metric_collection, overwriteMetrics=overwrite_metrics
    )
    try:
        body = evaluate_trace_request_body.model_dump(
            by_alias=True,
            exclude_none=True,
        )
    except AttributeError:
        # Pydantic version below 2.0
        body = evaluate_trace_request_body.dict(
            by_alias=True, exclude_none=True
        )

    await api.a_send_request(
        method=HttpMethods.POST,
        endpoint=Endpoints.EVALUATE_TRACE_ENDPOINT,
        body=body,
        url_params={"traceUuid": trace_uuid},
    )
