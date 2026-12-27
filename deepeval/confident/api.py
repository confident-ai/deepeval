import logging
import math
from typing import Dict, Optional, Any, NamedTuple, Union, Tuple
import aiohttp
import requests
from enum import Enum
import os
from datetime import datetime
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
    RetryCallState,
)
from pydantic import BaseModel, SecretStr
from pydantic.alias_generators import to_camel

import deepeval
from deepeval.key_handler import KEY_FILE_HANDLER, KeyValues
from deepeval.confident.types import (
    NULL,
    UNSET,
    ApiResponse,
    ConfidentApiError,
)
from deepeval.config.settings import get_settings
from deepeval.constants import SUPPORTED_CONFIDENT_REGIONS

CONFIDENT_API_KEY_ENV_VAR = "CONFIDENT_API_KEY"
API_BASE_URL = "https://api.confident-ai.com"
API_BASE_URL_EU = "https://eu.api.confident-ai.com"
retryable_exceptions = requests.exceptions.SSLError
# Same as the TypeScript client.
MAX_REQUEST_ATTEMPTS = 5
# Same value as aiohttp's default in `a_send_request`. `requests` applies it to
# connecting, to sending the body and to each read, not to the whole call.
DEFAULT_TIMEOUT_SECONDS = 300.0


def _infer_region_from_api_key(api_key: Optional[str]) -> Optional[str]:
    """
    Infer region from Confident API key prefix.

    Supported:
      - confident_eu_... => "EU"
      - confident_us_... => "US"

    Returns None if prefix is not recognized or api_key is falsy.
    """
    if not api_key:
        return None
    key = api_key.strip().lower()
    if key.startswith("confident_eu_"):
        return "EU"
    if key.startswith("confident_us_"):
        return "US"
    return None


class BackendResolution(NamedTuple):
    base_url: str
    region: Optional[str]
    # "custom_base_url" | "explicit_region" | "keystore_region"
    # | "api_key_prefix" | "default"
    source: str


def _normalize_region(region: Optional[str]) -> Optional[str]:
    """Return `region` uppercased if we route to it, else None."""
    if not region:
        return None
    normalized = str(region).strip().upper()
    return normalized if normalized in SUPPORTED_CONFIDENT_REGIONS else None


def _api_url_for_region(region: Optional[str]) -> str:
    if region == "EU":
        return API_BASE_URL_EU
    return API_BASE_URL


def resolve_backend() -> BackendResolution:
    """Resolve the Confident AI API base URL, along with the region and how
    it was decided.

    Single source of truth for backend routing: `get_base_api_url()` (used
    by all API calls) and `deepeval diagnose` (which displays the region and
    its provenance) both go through here, so the two cannot drift.
    """
    s = get_settings()
    if s.CONFIDENT_BASE_URL:
        return BackendResolution(
            s.CONFIDENT_BASE_URL.rstrip("/"), None, "custom_base_url"
        )

    # If the user has explicitly set a region, respect it.
    if s.CONFIDENT_REGION:
        return BackendResolution(
            _api_url_for_region(s.CONFIDENT_REGION),
            s.CONFIDENT_REGION,
            "explicit_region",
        )

    # Fall back to the legacy JSON keystore region, which covers keystore-only
    # setups. Unlike settings it is unvalidated, so a region we no longer route
    # to falls through to key-prefix inference rather than silently landing on
    # the US default.
    region = _normalize_region(
        KEY_FILE_HANDLER.fetch_data(KeyValues.CONFIDENT_REGION)
    )
    if region:
        return BackendResolution(
            _api_url_for_region(region), region, "keystore_region"
        )

    # Otherwise, infer region from the API key prefix.
    inferred = _infer_region_from_api_key(get_confident_api_key())
    if inferred:
        return BackendResolution(
            _api_url_for_region(inferred), inferred, "api_key_prefix"
        )

    # Default to US (backwards compatible)
    return BackendResolution(API_BASE_URL, "US", "default")


def get_base_api_url():
    return resolve_backend().base_url


def get_confident_api_key() -> Optional[str]:
    s = get_settings()
    key: Optional[SecretStr] = s.CONFIDENT_API_KEY
    return key.get_secret_value() if key else None


def set_confident_api_key(api_key: Optional[str]) -> None:
    """
    - Always updates runtime (os.environ) via settings.edit()
    - If DEEPEVAL_DEFAULT_SAVE is set, also persists to dotenv
    - Never writes secrets to the legacy JSON keystore (your Settings logic already skips secrets)
    """
    s = get_settings()
    save = (
        s.DEEPEVAL_DEFAULT_SAVE or None
    )  # e.g. "dotenv" or "dotenv:/path/.env"

    # If you *only* want runtime changes unless a default save is present:
    if save is None:
        with s.edit(persist=False):
            s.CONFIDENT_API_KEY = SecretStr(api_key) if api_key else None
    else:
        # Respect default save: update runtime + write to dotenv, but not JSON
        with s.edit(save=save, persist=None):
            s.CONFIDENT_API_KEY = SecretStr(api_key) if api_key else None


def is_confident():
    return get_confident_api_key() is not None


def log_retry_error(retry_state: RetryCallState):
    exception = retry_state.outcome.exception()
    logging.error(
        f"Confident AI Error: {exception}. Retrying: {retry_state.attempt_number} time(s)..."
    )


class HttpMethods(Enum):
    GET = "GET"
    POST = "POST"
    DELETE = "DELETE"
    PUT = "PUT"


class Endpoints(Enum):
    DATASETS_ENDPOINT = "/v1/datasets"
    DATASET_ALIAS_ENDPOINT = "/v1/datasets/:alias"
    DATASET_ALIAS_QUEUE_ENDPOINT = "/v1/datasets/:alias/queue"
    DATASET_ALIAS_VERSIONS_ENDPOINT = "/v1/datasets/:alias/versions"
    GOLDEN_ENDPOINT = "/v1/datasets/:alias/goldens/:goldenId"

    TEST_RUN_ENDPOINT = "/v1/test-run"
    EVAL_GATE_UNIT_TEST_RUNS_ENDPOINT = "/v1/eval-gate/unit-test-runs"
    EVAL_GATE_REPOSITORIES_ENDPOINT = "/v1/eval-gate/repositories"
    EVAL_GATE_REPOSITORY_ENDPOINT = "/v1/eval-gate/repositories/:repoId"
    TEST_RUN_STREAM_ENDPOINT = "/v1/test-run/stream"
    TEST_RUN_STREAM_EVENTS_ENDPOINT = "/v1/test-run/stream/:testRunId/events"
    TEST_RUN_STREAM_COMPLETE_ENDPOINT = (
        "/v1/test-run/stream/:testRunId/complete"
    )
    TEST_RUN_STREAM_CANCEL_ENDPOINT = "/v1/test-run/stream/:testRunId/cancel"
    TEST_RUN_STREAM_FAIL_ENDPOINT = "/v1/test-run/stream/:testRunId/fail"
    EXPERIMENT_ENDPOINT = "/v1/experiment"
    TRACES_ENDPOINT = "/v1/traces"
    PROMPTS_VERSION_ID_ENDPOINT = "/v1/prompts/:alias/versions/:version"
    PROMPTS_LABEL_ENDPOINT = "/v1/prompts/:alias/labels/:label"
    PROMPTS_VERSIONS_ENDPOINT = "/v1/prompts/:alias/versions"
    PROMPTS_COMMITS_ENDPOINT = "/v1/prompts/:alias/commits"
    PROMPTS_COMMIT_HASH_ENDPOINT = "/v1/prompts/:alias/commits/:hash"
    PROMPTS_BRANCHES_ENDPOINT = "/v1/prompts/:alias/branches"
    PROMPTS_BRANCH_ENDPOINT = "/v1/prompts/:alias/branches/:name"
    EVALUATE_ENDPOINT = "/v1/evaluate"

    EVALUATE_THREAD_ENDPOINT = "/v1/evaluate/threads/:threadId"
    EVALUATE_TRACE_ENDPOINT = "/v1/evaluate/traces/:traceUuid"
    EVALUATE_SPAN_ENDPOINT = "/v1/evaluate/spans/:spanUuid"

    METRICS_ENDPOINT = "/v1/metrics"
    METRIC_ENDPOINT = "/v1/metric/:name"

    GOVERNANCE_ASSESS_ENDPOINT = "/v1/governance/assess"

    RISK_ASSESSMENT_ENDPOINT = "/v1/risk-assessments"
    RT_FRAMEWORK_ENDPOINT = "/v1/rt-frameworks/:frameworkId"
    VULNERABILITIES_ENDPOINT = "/v1/vulnerabilities"
    VULNERABILITY_ENDPOINT = "/v1/vulnerabilities/:vulnerabilityId"

    V2_DATASETS_ENDPOINT = "/v2/datasets"
    V2_DATASET_GOLDENS_ENDPOINT = "/v2/datasets/:datasetId/goldens"
    V2_DATASET_GOLDEN_ENDPOINT = "/v2/datasets/:datasetId/goldens/:goldenId"
    V2_DATASET_INGESTION_TASKS_ENDPOINT = (
        "/v2/datasets/:datasetId/dataset-ingestion-tasks"
    )
    V2_DATASET_INGESTION_TASK_ENDPOINT = "/v2/datasets/:datasetId/dataset-ingestion-tasks/:datasetIngestionTaskId"
    V2_DATASET_RUN_ENDPOINT = "/v2/datasets/:datasetId/run"

    V2_PROMPTS_ENDPOINT = "/v2/prompts"
    V2_PROMPT_ENDPOINT = "/v2/prompts/:promptId"
    V2_PROMPT_LABELS_ENDPOINT = "/v2/prompts/:promptId/labels"
    V2_PROMPT_LABEL_ENDPOINT = "/v2/prompts/:promptId/labels/:label"
    V2_PROMPT_BRANCHES_ENDPOINT = "/v2/prompts/:promptId/branches"
    V2_PROMPT_BRANCH_MERGE_ENDPOINT = (
        "/v2/prompts/:promptId/branches/:branchId/merge"
    )
    V2_PROMPT_COMMIT_TEST_RUNS_ENDPOINT = (
        "/v2/prompts/:promptId/commits/:hash/test-runs"
    )
    V2_PROMPT_PULL_REQUESTS_ENDPOINT = "/v2/prompts/:promptId/pull-requests"
    V2_PROMPT_PULL_REQUEST_ENDPOINT = (
        "/v2/prompts/:promptId/pull-requests/:pullRequestId"
    )
    V2_PROMPT_PULL_REQUEST_CLOSE_ENDPOINT = (
        "/v2/prompts/:promptId/pull-requests/:pullRequestId/close"
    )
    V2_PROMPT_PULL_REQUEST_MERGE_ENDPOINT = (
        "/v2/prompts/:promptId/pull-requests/:pullRequestId/merge"
    )
    V2_PROMPT_ACTIONS_ENDPOINT = "/v2/prompts/:promptId/prompt-actions"
    V2_PROMPT_ACTION_ENDPOINT = (
        "/v2/prompts/:promptId/prompt-actions/:promptActionId"
    )

    V2_EVALUATOR_COLLECTIONS_ENDPOINT = "/v2/evaluator-collections"

    V2_ANNOTATIONS_ENDPOINT = "/v2/annotations"
    V2_ANNOTATION_ENDPOINT = "/v2/annotations/:annotationId"
    V2_ANNOTATION_QUEUES_ENDPOINT = "/v2/annotation-queues"
    V2_ANNOTATION_QUEUE_ENDPOINT = "/v2/annotation-queues/:annotationQueueId"
    V2_ANNOTATION_QUEUE_ITEMS_ENDPOINT = (
        "/v2/annotation-queues/:annotationQueueId/items"
    )
    V2_ANNOTATION_QUEUE_ITEM_ANNOTATE_ENDPOINT = (
        "/v2/annotation-queues/:annotationQueueId/items/:queueItemId/annotate"
    )
    V2_ANNOTATION_QUEUE_BATCH_ANNOTATE_ENDPOINT = (
        "/v2/annotation-queues/:annotationQueueId/batch-annotate"
    )
    V2_QUEUE_INGESTION_TASKS_ENDPOINT = (
        "/v2/annotation-queues/:annotationQueueId/queue-ingestion-tasks"
    )
    V2_QUEUE_INGESTION_TASK_ENDPOINT = "/v2/annotation-queues/:annotationQueueId/queue-ingestion-tasks/:queueIngestionTaskId"


def _sanitize_body(obj):
    """Recursively replace non-finite floats (NaN, Inf, -Inf) with None.

    Python's json.dumps() happily serializes float('nan') as the
    literal token ``NaN`` which is **not** valid JSON and causes
    server-side parsing failures.  This helper walks any dict/list
    structure and neutralises those values before the payload is
    handed to the HTTP layer.
    """
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_body(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_body(v) for v in obj]
    return obj


class Api:
    def __init__(
        self,
        api_key: Optional[str] = None,
        verify_ssl: Optional[bool] = None,
    ):
        if api_key is None:
            api_key = get_confident_api_key()

        if not api_key:
            raise ValueError(
                f"No Confident API key found. Please run `deepeval login` or set the {CONFIDENT_API_KEY_ENV_VAR} environment variable in the CLI."
            )

        self.api_key = api_key
        self._headers = {
            "Content-Type": "application/json",
            "CONFIDENT-API-KEY": api_key,
            "X-DeepEval-Version": deepeval.__version__,
        }
        self.base_api_url = get_base_api_url()

        # Resolve SSL verification. Explicit constructor argument wins;
        # otherwise fall back to the CONFIDENT_DISABLE_SSL setting.
        if verify_ssl is None:
            verify_ssl = not bool(get_settings().CONFIDENT_DISABLE_SSL)
        self.verify_ssl = verify_ssl

    @retry(
        stop=stop_after_attempt(MAX_REQUEST_ATTEMPTS),
        wait=wait_exponential_jitter(initial=1, exp_base=2, jitter=2, max=10),
        retry=retry_if_exception_type(retryable_exceptions),
        before_sleep=log_retry_error,
        reraise=True,
    )
    def _http_request(
        self,
        method: str,
        url: str,
        headers=None,
        json=None,
        params=None,
        timeout: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ):
        session = requests.Session()
        return session.request(
            method=method,
            url=url,
            headers=headers,
            json=json,
            params=params,
            verify=self.verify_ssl,
            timeout=timeout,
        )

    def _handle_response(
        self, response_data: Union[dict, Any]
    ) -> Tuple[Any, Optional[str]]:
        if not isinstance(response_data, dict):
            return response_data, None

        try:
            api_response = ApiResponse(**response_data)
        except Exception:
            return response_data, None

        if api_response.deprecated:
            deprecation_msg = "You are using a deprecated API endpoint. Please update your deepeval version."
            if api_response.link:
                deprecation_msg += f" See: {api_response.link}"
            logging.warning(deprecation_msg)

        if not api_response.success:
            error_message = api_response.error or "Request failed"
            raise ConfidentApiError(error_message, api_response.link)

        return api_response.data, api_response.link

    def send_request(
        self,
        method: HttpMethods,
        endpoint: Endpoints,
        body=None,
        params=None,
        url_params=None,
        timeout: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> Tuple[Any, Optional[str]]:
        url = f"{self.base_api_url}{endpoint.value}"

        # Replace URL parameters if provided
        if url_params:
            for key, value in url_params.items():
                placeholder = f":{key}"
                if placeholder in url:
                    url = url.replace(placeholder, str(value))

        if body is not None:
            body = _sanitize_body(body)

        res = self._http_request(
            method=method.value,
            url=url,
            headers=self._headers,
            json=body,
            params=params,
            timeout=timeout,
        )

        if res.status_code == 200:
            try:
                response_data = res.json()
                return self._handle_response(response_data)
            except ValueError:
                return res.text, None
        else:
            try:
                error_data = res.json()
                return self._handle_response(error_data)
            except (ValueError, ConfidentApiError) as e:
                if isinstance(e, ConfidentApiError):
                    raise e
                error_message = (
                    error_data.get("error", res.text)
                    if "error_data" in locals()
                    else res.text
                )
                raise Exception(error_message)

    async def a_send_request(
        self,
        method: HttpMethods,
        endpoint: Endpoints,
        body=None,
        params=None,
        url_params=None,
    ) -> Tuple[Any, Optional[str]]:
        url = f"{self.base_api_url}{endpoint.value}"

        if url_params:
            for key, value in url_params.items():
                placeholder = f":{key}"
                if placeholder in url:
                    url = url.replace(placeholder, str(value))

        if body is not None:
            body = _sanitize_body(body)

        async with aiohttp.ClientSession() as session:
            async with session.request(
                method=method.value,
                url=url,
                headers=self._headers,
                json=body,
                params=params,
                ssl=self.verify_ssl,
            ) as res:
                if res.status == 200:
                    try:
                        response_data = await res.json()
                        return self._handle_response(response_data)
                    except aiohttp.ContentTypeError:
                        return await res.text(), None
                else:
                    try:
                        error_data = await res.json()
                        return self._handle_response(error_data)
                    except (aiohttp.ContentTypeError, ConfidentApiError) as e:
                        if isinstance(e, ConfidentApiError):
                            raise e
                        error_message = (
                            error_data.get("error", await res.text())
                            if "error_data" in locals()
                            else await res.text()
                        )
                        raise Exception(error_message)


def query_params(**params: Any) -> Optional[Dict[str, str]]:
    """Encode query params as the strings the API expects, dropping unset ones.

    aiohttp rejects None and non-string values, so every value is encoded here
    rather than left to the HTTP client.
    """
    encoded = {}
    for name, value in params.items():
        if value is None:
            continue
        if isinstance(value, bool):
            encoded[name] = "true" if value else "false"
        elif isinstance(value, datetime):
            encoded[name] = value.isoformat()
        elif isinstance(value, Enum):
            encoded[name] = str(value.value)
        else:
            encoded[name] = str(value)
    return encoded or None


def resolve_id_by_alias(
    api: Api,
    endpoint: Endpoints,
    collection_key: str,
    alias: str,
    resource_name: str,
) -> str:
    """Look up the id of the resource whose alias is exactly `alias`.

    Only an exact match counts: a server that ignores the `alias` filter
    returns every resource, and a partial or case-insensitive match would
    resolve to the wrong one.
    """
    data, _ = api.send_request(
        method=HttpMethods.GET,
        endpoint=endpoint,
        params={"alias": alias},
    )
    return _find_id(data.get(collection_key), "alias", alias, resource_name)


def resolve_id_by_name(
    api: Api,
    endpoint: Endpoints,
    collection_key: str,
    name: str,
    resource_name: str,
) -> str:
    """Look up the id of the resource whose name is exactly `name`."""
    data, _ = api.send_request(method=HttpMethods.GET, endpoint=endpoint)
    return _find_id(data.get(collection_key), "name", name, resource_name)


def _find_id(
    resources: Optional[list], field: str, value: str, resource_name: str
) -> str:
    for resource in resources or []:
        if resource.get(field) == value:
            return resource["id"]
    raise ConfidentApiError(
        f"No {resource_name} with {field} '{value}' exists in your project."
    )


def request_body(**fields: Any) -> Dict[str, Any]:
    """A request body from keyword arguments, for methods that take each field
    as its own argument: arguments left as None are not sent, and names are
    sent in camelCase."""
    return {
        to_camel(name): None if value is NULL else _to_json(value)
        for name, value in fields.items()
        if value is not None and value is not UNSET
    }


def config_fields(config: Optional[Any]) -> Dict[str, Any]:
    """The request fields a settings object such as `AssignmentConfig` stands
    for, ready to spread into `request_body`; nothing when it isn't given."""
    if config is None or config is UNSET:
        return {}
    return config.to_api_fields()


def _to_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(by_alias=True, exclude_none=True, mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_json(item) for key, item in value.items()}
    return value
