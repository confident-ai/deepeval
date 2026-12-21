from __future__ import annotations

import inspect
import logging
import warnings
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI

import deepeval.models.llms.amazon_bedrock_model as bedrock_mod
import deepeval.models.llms.azure_model as azure_mod
import deepeval.models.llms.gemini_model as gemini_mod
import deepeval.models.llms.local_model as local_mod
from deepeval.cli.red_team.model_callback import load_model
from deepeval.models import (
    AmazonBedrockModel,
    AzureOpenAIModel,
    GeminiModel,
    LocalModel,
)
from tests.test_core.stubs import _make_fake_genai_module, _RecordingClient


def _strict_client_cls(real_cls):
    """Return a _RecordingClient subclass validating kwargs against real_cls.__init__."""
    sig = inspect.signature(real_cls.__init__)

    class _StrictRecordingClient(_RecordingClient):
        def __init__(self, *args, **kwargs):
            sig.bind(None, *args, **kwargs)
            super().__init__(*args, **kwargs)

    return _StrictRecordingClient


def _make_strict_fake_genai_module():
    """Like _make_fake_genai_module(), but Client rejects unknown kwargs such as model_name."""
    base = _make_fake_genai_module()

    class _StrictGenAIClient(_RecordingClient):
        def __init__(
            self,
            *,
            vertexai=None,
            api_key=None,
            credentials=None,
            project=None,
            location=None,
        ):
            kwargs = {}
            if vertexai is not None:
                kwargs["vertexai"] = vertexai
            if api_key is not None:
                kwargs["api_key"] = api_key
            if credentials is not None:
                kwargs["credentials"] = credentials
            if project is not None:
                kwargs["project"] = project
            if location is not None:
                kwargs["location"] = location
            super().__init__(**kwargs)

    return SimpleNamespace(
        Client=_StrictGenAIClient,
        AsyncClient=_StrictGenAIClient,
        types=base.types,
    )


def _make_fake_bedrock_deps():
    recorded_client_kwargs = []

    class _FakeConfig:
        def __init__(self, retries=None):
            self.retries = retries

    class _FakeSession:
        @asynccontextmanager
        async def create_client(
            self,
            service_name,
            *,
            region_name=None,
            config=None,
            aws_access_key_id=None,
            aws_secret_access_key=None,
            aws_session_token=None,
        ):
            kw = {
                "service_name": service_name,
                "region_name": region_name,
                "config": config,
                "aws_access_key_id": aws_access_key_id,
                "aws_secret_access_key": aws_secret_access_key,
                "aws_session_token": aws_session_token,
            }
            recorded_client_kwargs.append(kw)
            yield SimpleNamespace(**kw)

    aiobotocore_session = SimpleNamespace(get_session=lambda: _FakeSession())
    botocore_module = SimpleNamespace(
        config=SimpleNamespace(Config=_FakeConfig)
    )

    def _require_dependency(name, *args, **kwargs):
        if name == "aiobotocore.session":
            return aiobotocore_session
        if name == "botocore":
            return botocore_module
        raise AssertionError(f"Unexpected dependency requested: {name}")

    return _require_dependency, recorded_client_kwargs


@pytest.mark.parametrize(
    "spec",
    [
        {
            "provider": "azure",
            "model": "gpt-4o",
            "deployment_name": "dep-1",
            "api_key": "az-key",
            "openai_api_version": "2024-06-01",
            "endpoint": "https://example.openai.azure.com/",
            "temperature": 0.2,
        },
        {
            "provider": "azure",
            "model_name": "gpt-4o",
            "deployment_name": "dep-1",
            "azure_openai_api_key": "az-key",
            "api_version": "2024-06-01",
            "azure_endpoint": "https://example.openai.azure.com/",
            "temperature": 0.2,
        },
        {
            "provider": "azure",
            "model": "gpt-4o",
            "deployment_name": "dep-1",
            "api_key": "az-key",
            "api_version": "2024-06-01",
            "base_url": "https://example.openai.azure.com/",
            "temperature": 0.2,
        },
    ],
    ids=["legacy_endpoint", "legacy_azure_keys", "canonical_keys"],
)
def test_load_model_azure_uses_canonical_kwargs_and_no_leaked_client_kwargs(
    monkeypatch, caplog, spec
):
    monkeypatch.setattr(
        azure_mod,
        "AzureOpenAI",
        _strict_client_cls(AzureOpenAI),
        raising=True,
    )
    monkeypatch.setattr(
        azure_mod,
        "AsyncAzureOpenAI",
        _strict_client_cls(AsyncAzureOpenAI),
        raising=True,
    )

    with (
        caplog.at_level(logging.WARNING, logger="deepeval.models.utils"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", DeprecationWarning)
        model = load_model(spec)

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert caplog.records == []
    assert isinstance(model, AzureOpenAIModel)
    assert model.name == "gpt-4o"
    assert model.deployment_name == "dep-1"
    assert model.api_version == "2024-06-01"
    assert model.base_url == "https://example.openai.azure.com"
    assert model.temperature == pytest.approx(0.2)
    assert model.kwargs == {}

    for async_mode in (False, True):
        client = model.load_model(async_mode=async_mode)
        assert client.kwargs["api_key"] == "az-key"
        assert client.kwargs["api_version"] == "2024-06-01"
        assert (
            client.kwargs["azure_endpoint"]
            == "https://example.openai.azure.com"
        )
        assert client.kwargs["azure_deployment"] == "dep-1"
        assert "model_name" not in client.kwargs
        assert "openai_api_version" not in client.kwargs


def test_load_model_local_uses_model_kwarg_and_no_leaked_client_kwargs(
    monkeypatch,
):
    monkeypatch.setattr(
        local_mod, "OpenAI", _strict_client_cls(OpenAI), raising=True
    )
    monkeypatch.setattr(
        local_mod, "AsyncOpenAI", _strict_client_cls(AsyncOpenAI), raising=True
    )

    model = load_model(
        {
            "provider": "local",
            "model": "llama3",
            "base_url": "http://localhost:8000/v1",
            "api_key": "local-key",
            "temperature": 0.3,
        }
    )

    assert isinstance(model, LocalModel)
    assert model.name == "llama3"
    assert model.base_url == "http://localhost:8000/v1"
    assert model.temperature == pytest.approx(0.3)
    assert model.kwargs == {}

    for async_mode in (False, True):
        client = model.load_model(async_mode=async_mode)
        assert client.kwargs["api_key"] == "local-key"
        assert client.kwargs["base_url"] == "http://localhost:8000/v1"
        assert "model_name" not in client.kwargs


def test_load_model_gemini_api_key_sets_model_and_clean_client_kwargs(
    monkeypatch,
):
    monkeypatch.setattr(
        gemini_mod,
        "require_dependency",
        lambda *args, **kwargs: _make_strict_fake_genai_module(),
        raising=True,
    )

    model = load_model(
        {
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "api_key": "gemini-secret",
            "temperature": 0.4,
        }
    )

    assert isinstance(model, GeminiModel)
    assert model.name == "gemini-2.5-flash"
    assert model.temperature == pytest.approx(0.4)
    assert model.kwargs == {}
    assert model.model.kwargs == {"api_key": "gemini-secret"}


def test_load_model_gemini_vertexai_sets_model_and_clean_client_kwargs(
    monkeypatch,
):
    monkeypatch.setattr(
        gemini_mod,
        "require_dependency",
        lambda *args, **kwargs: _make_strict_fake_genai_module(),
        raising=True,
    )

    model = load_model(
        {
            "provider": "gemini",
            "model": "gemini-2.5-pro",
            "project": "my-gcp-project",
            "location": "us-central1",
            "temperature": 0.1,
        }
    )

    assert isinstance(model, GeminiModel)
    assert model.name == "gemini-2.5-pro"
    assert model.project == "my-gcp-project"
    assert model.location == "us-central1"
    assert model.temperature == pytest.approx(0.1)
    assert model.kwargs == {}
    assert model.model.kwargs["vertexai"] is True
    assert model.model.kwargs["project"] == "my-gcp-project"
    assert model.model.kwargs["location"] == "us-central1"
    assert "model_name" not in model.model.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec,expected_model,expected_region,expected_gen_kwargs",
    [
        (
            {
                "provider": "bedrock",
                "model": "anthropic.claude-sonnet-4-20250514-v1:0",
                "region_name": "us-east-1",
                "aws_access_key_id": "ak",
                "aws_secret_access_key": "sk",
                "temperature": 0.25,
            },
            "anthropic.claude-sonnet-4-20250514-v1:0",
            "us-east-1",
            {"temperature": 0.25},
        ),
        (
            {
                "provider": "bedrock",
                "model_id": "amazon.nova-pro-v1:0",
                "region": "us-west-2",
                "aws_access_key_id": "ak",
                "aws_secret_access_key": "sk",
            },
            "amazon.nova-pro-v1:0",
            "us-west-2",
            {},
        ),
        (
            {
                "provider": "bedrock",
                "model": "amazon.nova-pro-v1:0",
                "region": "us-west-2",
                "temperature": 0,
            },
            "amazon.nova-pro-v1:0",
            "us-west-2",
            {"temperature": 0},
        ),
        (
            {
                "provider": "bedrock",
                "model": "amazon.nova-lite-v1:0",
                "region": "eu-west-1",
                "temperature": None,
                "generation_kwargs": {"maxTokens": 256},
            },
            "amazon.nova-lite-v1:0",
            "eu-west-1",
            {"maxTokens": 256},
        ),
        (
            {
                "provider": "bedrock",
                "model": "amazon.nova-lite-v1:0",
                "region": "eu-west-1",
                "generation_kwargs": {"temperature": 0.7, "maxTokens": 128},
            },
            "amazon.nova-lite-v1:0",
            "eu-west-1",
            {"temperature": 0.7, "maxTokens": 128},
        ),
        (
            {
                "provider": "bedrock",
                "model": "amazon.nova-lite-v1:0",
                "region": "eu-west-1",
                "temperature": 0.3,
                "generation_kwargs": {"temperature": 0.7, "maxTokens": 128},
            },
            "amazon.nova-lite-v1:0",
            "eu-west-1",
            {"temperature": 0.3, "maxTokens": 128},
        ),
    ],
    ids=[
        "legacy_region_and_temp",
        "canonical_model_id_default_temp",
        "explicit_zero_temp",
        "none_temp_preserves_gen_kwargs",
        "gen_kwargs_temp_not_clobbered_by_default",
        "explicit_temp_overrides_gen_kwargs",
    ],
)
async def test_load_model_bedrock_uses_canonical_kwargs_and_generation_kwargs(
    monkeypatch,
    caplog,
    spec,
    expected_model,
    expected_region,
    expected_gen_kwargs,
):
    fake_require_dep, recorded_clients = _make_fake_bedrock_deps()
    monkeypatch.setattr(
        bedrock_mod, "require_dependency", fake_require_dep, raising=True
    )

    with (
        caplog.at_level(logging.WARNING, logger="deepeval.models.utils"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", DeprecationWarning)
        model = load_model(spec)

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert caplog.records == []
    assert isinstance(model, AmazonBedrockModel)
    assert model.name == expected_model
    assert model.region == expected_region
    assert model.kwargs == {}
    assert model.generation_kwargs == expected_gen_kwargs
    assert (
        model.get_converse_request_body("hello")["inferenceConfig"]
        == expected_gen_kwargs
    )

    async with model._get_client():
        pass

    assert len(recorded_clients) == 1
    assert recorded_clients[0]["region_name"] == expected_region
