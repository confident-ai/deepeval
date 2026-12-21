from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import warnings

import pytest
from pydantic import AnyUrl, BaseModel

from deepeval.models import OpenRouterModel, PortkeyModel


class Verdict(BaseModel):
    answer: str


def _make_gateway(model_cls, create_fn, monkeypatch, settings, **extra_kwargs):
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_fn))
    )
    monkeypatch.setattr(model_cls, "load_model", lambda *args, **kwargs: client)
    with settings.edit(persist=False):
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 1
        settings.DEEPEVAL_DISABLE_TIMEOUTS = True

    if model_cls is PortkeyModel:
        return PortkeyModel(
            model="offline-model",
            api_key="offline-key",
            base_url=AnyUrl("https://example.invalid/v1"),
            provider="openai",
            **extra_kwargs,
        )
    return OpenRouterModel(
        model="openai/gpt-4o-mini",
        api_key="offline-key",
        base_url=AnyUrl("https://example.invalid/v1"),
        **extra_kwargs,
    )


def _completion(content: str, *, usage=None, cost=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
        cost=cost,
    )


@pytest.mark.parametrize("model_cls", [OpenRouterModel, PortkeyModel])
def test_generate_without_usage_returns_output_and_none_cost(
    model_cls, monkeypatch, settings
):
    create = AsyncMock(return_value=_completion("hello", usage=None))
    model = _make_gateway(model_cls, create, monkeypatch, settings)

    output, cost = model.generate("hi")

    assert output == "hello"
    assert cost is None
    assert create.await_count == 1


@pytest.mark.parametrize("model_cls", [OpenRouterModel, PortkeyModel])
def test_generate_with_schema_and_missing_usage_does_not_fallback(
    model_cls, monkeypatch, settings
):
    create = AsyncMock(
        return_value=_completion('{"answer": "yes"}', usage=None, cost=0.12)
    )
    model = _make_gateway(model_cls, create, monkeypatch, settings)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output, cost = model.generate("hi", schema=Verdict)

    assert output == Verdict(answer="yes")
    assert cost == pytest.approx(0.12)
    assert create.await_count == 1
    assert caught == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model_cls", [OpenRouterModel, PortkeyModel])
async def test_a_generate_raw_response_handles_missing_usage(
    model_cls, monkeypatch, settings
):
    response = _completion("raw", usage=None)
    create = AsyncMock(return_value=response)
    model = _make_gateway(model_cls, create, monkeypatch, settings)

    raw, cost = await model.a_generate_raw_response("hi", top_logprobs=3)

    assert raw is response
    assert cost is None


@pytest.mark.parametrize("model_cls", [OpenRouterModel, PortkeyModel])
def test_sync_raw_response_and_samples_handle_missing_usage(
    model_cls, monkeypatch, settings
):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="a")),
            SimpleNamespace(message=SimpleNamespace(content="b")),
        ],
        usage=None,
        cost=0.05,
    )
    create = MagicMock(return_value=response)
    model = _make_gateway(model_cls, create, monkeypatch, settings)

    raw, raw_cost = model.generate_raw_response("hi")
    samples, sample_cost = model.generate_samples("hi", n=2, temperature=0.5)

    assert raw is response
    assert raw_cost == pytest.approx(0.05)
    assert samples == ["a", "b"]
    assert sample_cost == pytest.approx(0.05)


@pytest.mark.parametrize("model_cls", [OpenRouterModel, PortkeyModel])
def test_custom_prices_do_not_report_zero_when_usage_is_missing(
    model_cls, monkeypatch, settings
):
    reported = _completion("paid", usage=None, cost=0.18)
    unknown = _completion("unpriced", usage=None, cost=None)
    create = AsyncMock(side_effect=[reported, unknown])
    model = _make_gateway(
        model_cls,
        create,
        monkeypatch,
        settings,
        cost_per_input_token=0.001,
        cost_per_output_token=0.002,
    )

    out_reported, cost_reported = model.generate("first")
    out_unknown, cost_unknown = model.generate("second")

    assert out_reported == "paid"
    assert cost_reported == pytest.approx(0.18)
    assert out_unknown == "unpriced"
    assert cost_unknown is None
