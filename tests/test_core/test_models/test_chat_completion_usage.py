import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from deepeval.models.llms.azure_model import AzureOpenAIModel
from deepeval.models.llms.openai_model import OpenAIModel


class Answer(BaseModel):
    answer: str


@pytest.fixture(params=[OpenAIModel, AzureOpenAIModel])
def model(request):
    if request.param is AzureOpenAIModel:
        return AzureOpenAIModel(
            model="gpt-4.1",
            api_key="unused",
            deployment_name="test",
            base_url="https://example.invalid",
            api_version="2024-02-15-preview",
        )
    return OpenAIModel(model="gpt-4.1", api_key="unused")


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("mode", ["text", "parsed", "json", "raw"])
def test_completion_without_usage(model, monkeypatch, async_mode, mode):
    message = SimpleNamespace(
        content='{"answer":"yes"}', parsed=Answer(answer="yes")
    )
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=message)], usage=None
    )
    send = (AsyncMock if async_mode else Mock)(return_value=completion)
    client = Mock()
    client.chat.completions.create = send
    client.beta.chat.completions.parse = send
    monkeypatch.setattr(model, "load_model", lambda async_mode: client)
    if mode == "json":
        monkeypatch.setattr(
            model.model_data, "supports_structured_outputs", False
        )
        monkeypatch.setattr(model.model_data, "supports_json", True)

    method = "generate_raw_response" if mode == "raw" else "generate"
    generate = getattr(model, ("a_" if async_mode else "") + method)
    kwargs = {"schema": Answer} if mode in ("parsed", "json") else {}
    result = generate("question", **kwargs)
    output, cost = asyncio.run(result) if async_mode else result

    send.assert_called_once()
    if mode == "raw":
        assert output is completion
    elif mode == "text":
        assert output == message.content
    else:
        assert output == message.parsed
    assert cost is None


def test_partial_usage_preserves_known_tokens_without_pricing(
    model, monkeypatch
):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=7)
    )
    monkeypatch.setattr(model, "load_model", lambda async_mode: client)

    _, cost = model.generate_raw_response("question")

    assert cost.value is None
    assert cost.input_tokens == 7
    assert cost.output_tokens is None


def test_pricing_receives_zero_and_audio_token_counts(model, monkeypatch):
    usage = SimpleNamespace(
        prompt_tokens=7,
        completion_tokens=0,
        prompt_tokens_details=SimpleNamespace(audio_tokens=2),
    )
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(usage=usage)
    monkeypatch.setattr(model, "load_model", lambda async_mode: client)
    price = Mock(return_value=0.25)
    monkeypatch.setattr(model, "calculate_cost", price)

    _, cost = model.generate_raw_response("question")

    price.assert_called_once_with(7, 0, 2)
    assert cost == 0.25
