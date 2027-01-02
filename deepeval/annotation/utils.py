from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from deepeval.confident.api import Api, Endpoints, HttpMethods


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
