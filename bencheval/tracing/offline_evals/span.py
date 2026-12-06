from bencheval.confident.api import Api, Endpoints, HttpMethods
from bencheval.tracing.offline_evals.api import EvaluateSpanRequestBody


def evaluate_span(
    span_uuid: str, metric_collection: str, overwrite_metrics: bool = False
):
    api = Api()

    evaluate_span_request_body = EvaluateSpanRequestBody(
        metricCollection=metric_collection, overwriteMetrics=overwrite_metrics
    )
    try:
        body = evaluate_span_request_body.model_dump(
            by_alias=True,
            exclude_none=True,
        )
    except AttributeError:
        # Pydantic version below 2.0
        body = evaluate_span_request_body.dict(by_alias=True, exclude_none=True)

    api.send_request(
        method=HttpMethods.POST,
        endpoint=Endpoints.EVALUATE_SPAN_ENDPOINT,
        body=body,
        url_params={"spanUuid": span_uuid},
    )


async def a_evaluate_span(
    span_uuid: str, metric_collection: str, overwrite_metrics: bool = False
):
    api = Api()

    evaluate_span_request_body = EvaluateSpanRequestBody(
        metricCollection=metric_collection, overwriteMetrics=overwrite_metrics
    )
    try:
        body = evaluate_span_request_body.model_dump(
            by_alias=True,
            exclude_none=True,
        )
    except AttributeError:
        # Pydantic version below 2.0
        body = evaluate_span_request_body.dict(by_alias=True, exclude_none=True)

    await api.a_send_request(
        method=HttpMethods.POST,
        endpoint=Endpoints.EVALUATE_SPAN_ENDPOINT,
        body=body,
        url_params={"spanUuid": span_uuid},
    )
