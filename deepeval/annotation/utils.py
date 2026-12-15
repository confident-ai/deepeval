from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Iterable, Optional, Tuple

from pydantic import TypeAdapter

from deepeval.confident.api import Api, Endpoints, HttpMethods
from deepeval.test_case.llm_test_case import MLLMImage, collect_images_mapping

_IMAGES_MAPPING_ADAPTER = TypeAdapter(Dict[str, MLLMImage])


@dataclass(frozen=True)
class ApiRequest:
    method: HttpMethods
    endpoint: Endpoints
    url_params: Optional[Dict[str, str]] = None
    params: Optional[Dict[str, str]] = None
    body: Optional[Any] = None


def send(request: ApiRequest) -> Tuple[Any, Optional[str]]:
    return Api().send_request(
        method=request.method,
        endpoint=request.endpoint,
        url_params=request.url_params,
        params=request.params,
        body=request.body,
    )


async def a_send(request: ApiRequest) -> Tuple[Any, Optional[str]]:
    return await Api().a_send_request(
        method=request.method,
        endpoint=request.endpoint,
        url_params=request.url_params,
        params=request.params,
        body=request.body,
    )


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


def serialize_images_mapping(
    texts: Iterable[Any],
) -> Optional[Dict[str, Any]]:
    images_mapping = collect_images_mapping(texts)
    if images_mapping is None:
        return None
    return _IMAGES_MAPPING_ADAPTER.dump_python(
        images_mapping, exclude_none=True
    )
