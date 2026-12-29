from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from deepeval.models.llms.anthropic_model import AnthropicModel


class _Verdict(BaseModel):
    verdict: str


class _FakeMessagesClient:
    def __init__(self, response):
        self.response = response
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        return self.response


class _FakeAsyncMessagesClient:
    def __init__(self, response):
        self.response = response
        self.messages = SimpleNamespace(create=self._acreate)

    async def _acreate(self, **kwargs):
        return self.response


def _build_anthropic_model(mock_require_dep, settings, response):
    with settings.edit(persist=False):
        settings.ANTHROPIC_COST_PER_INPUT_TOKEN = 1e-6
        settings.ANTHROPIC_COST_PER_OUTPUT_TOKEN = 2e-6

    sync_client = _FakeMessagesClient(response)
    async_client = _FakeAsyncMessagesClient(response)
    mock_require_dep.return_value = SimpleNamespace(
        Anthropic=lambda *a, **kw: sync_client,
        AsyncAnthropic=lambda *a, **kw: async_client,
    )
    return AnthropicModel(model="claude-3-7-sonnet-latest", api_key="test-key")


@pytest.mark.parametrize(
    "usage",
    [
        None,
        SimpleNamespace(input_tokens=None, output_tokens=10),
        SimpleNamespace(input_tokens=10, output_tokens=None),
        SimpleNamespace(),
    ],
)
@patch("deepeval.models.llms.anthropic_model.require_dependency")
def test_anthropic_generate_handles_missing_usage_metadata(
    mock_require_dep, settings, usage
):
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"verdict": "yes"}')],
        usage=usage,
    )
    model = _build_anthropic_model(mock_require_dep, settings, response)

    text, text_cost = model.generate("hello")
    verdict, schema_cost = model.generate("hello", schema=_Verdict)

    assert text == '{"verdict": "yes"}'
    assert text_cost is None
    assert verdict.verdict == "yes"
    assert schema_cost is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [
        None,
        SimpleNamespace(input_tokens=None, output_tokens=5),
        SimpleNamespace(input_tokens=5, output_tokens=None),
    ],
)
@patch("deepeval.models.llms.anthropic_model.require_dependency")
async def test_anthropic_a_generate_handles_missing_usage_metadata(
    mock_require_dep, settings, usage
):
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"verdict": "no"}')],
        usage=usage,
    )
    model = _build_anthropic_model(mock_require_dep, settings, response)

    text, text_cost = await model.a_generate("hello")
    verdict, schema_cost = await model.a_generate("hello", schema=_Verdict)

    assert text == '{"verdict": "no"}'
    assert text_cost is None
    assert verdict.verdict == "no"
    assert schema_cost is None


@patch("deepeval.models.llms.anthropic_model.require_dependency")
def test_anthropic_generate_computes_cost_when_usage_present(
    mock_require_dep, settings
):
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hello world")],
        usage=SimpleNamespace(input_tokens=100, output_tokens=50),
    )
    model = _build_anthropic_model(mock_require_dep, settings, response)

    text, cost = model.generate("hello")

    assert text == "hello world"
    assert cost is not None
    assert cost > 0
