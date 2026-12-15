import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import warnings

import pytest
from pydantic import AnyUrl, BaseModel, ValidationError

from deepeval.models import OpenRouterModel, PortkeyModel
from deepeval.models import retry_policy


class Verdict(BaseModel):
    answer: str


class ProviderFailure(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture(params=[OpenRouterModel, PortkeyModel])
def gateway(request, monkeypatch, settings):
    create = AsyncMock()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    model_class = request.param
    monkeypatch.setattr(
        model_class, "load_model", lambda *args, **kwargs: client
    )
    with settings.edit(persist=False):
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1
        settings.DEEPEVAL_DISABLE_TIMEOUTS = True
    if model_class is PortkeyModel:
        model = PortkeyModel(
            model="offline-model",
            api_key="offline-key",
            base_url=AnyUrl("https://example.invalid/v1"),
            provider="openai",
        )
    else:
        model = OpenRouterModel(model="offline-model", api_key="offline-key")
    return model, create


def generate(model, async_mode):
    if async_mode:
        return asyncio.run(model.a_generate("Evaluate this", schema=Verdict))
    return model.generate("Evaluate this", schema=Verdict)


def completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3),
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "error",
    [
        ProviderFailure(401, "Invalid API key"),
        ProviderFailure(429, "Rate limit reached for json_schema requests"),
        ProviderFailure(503, "response_format service unavailable"),
        ProviderFailure(400, "Input exceeds context length"),
        ProviderFailure(404, "Model not found"),
        ConnectionError("Connection refused"),
    ],
)
def test_unrelated_failures_do_not_trigger_schema_fallback(
    gateway, async_mode, error
):
    model, create = gateway
    create.side_effect = error
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(type(error)) as raised:
            generate(model, async_mode)
    assert raised.value is error
    assert create.await_count == 1
    assert "response_format" in create.await_args.kwargs
    assert not caught, [str(warning.message) for warning in caught]


@pytest.mark.parametrize("async_mode", [False, True])
def test_schema_rejection_still_falls_back_to_text(gateway, async_mode):
    model, create = gateway
    create.side_effect = [
        ProviderFailure(400, "response_format json_schema is not supported"),
        completion('{"answer": "accepted"}'),
    ]
    with pytest.warns(UserWarning, match="Falling back to regular generation"):
        result, _ = generate(model, async_mode)
    assert result == Verdict(answer="accepted")
    assert create.await_count == 2
    first, second = create.await_args_list
    assert "response_format" in first.kwargs
    assert "response_format" not in second.kwargs


@pytest.mark.parametrize("async_mode", [False, True])
def test_transient_error_retries_the_structured_request(
    gateway, async_mode, settings, monkeypatch
):
    model, create = gateway
    monkeypatch.setitem(
        retry_policy._STATIC_PRED_BY_SLUG,
        model.PROVIDER_SLUG.value,
        lambda error: getattr(error, "status_code", None) == 429,
    )
    model._retry = retry_policy.create_retry_decorator(model.PROVIDER_SLUG)
    with settings.edit(persist=False):
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 2
        settings.DEEPEVAL_RETRY_INITIAL_SECONDS = 0
        settings.DEEPEVAL_RETRY_JITTER = 0
    create.side_effect = [
        ProviderFailure(429, "Rate limit reached"),
        completion('{"answer": "retried"}'),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result, _ = generate(model, async_mode)
    assert result == Verdict(answer="retried")
    assert create.await_count == 2
    assert all(
        "response_format" in call.kwargs for call in create.await_args_list
    )
    assert not any(
        issubclass(warning.category, UserWarning) for warning in caught
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_invalid_structured_response_is_not_retried_as_text(
    gateway, async_mode
):
    model, create = gateway
    create.return_value = completion('{"wrong_field": "invalid"}')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValidationError):
            generate(model, async_mode)
    assert create.await_count == 1
    assert not caught
