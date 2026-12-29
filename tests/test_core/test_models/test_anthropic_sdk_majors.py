"""AnthropicModel against the `messages.create` signatures of anthropic SDK
majors. anthropic 1.0 removed `temperature`, `top_p` and `top_k`."""

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from deepeval.models.llms.anthropic_model import AnthropicModel


class _Verdict(BaseModel):
    verdict: str


_OMIT = object()


class _SdkMessages:
    """`messages.create` with the keyword-only signature of a real SDK.

    Like the SDK, it raises TypeError on an argument it does not declare,
    and merges `extra_body` into the JSON body it records as `sent`.
    """

    def __init__(self):
        self.sent = []

    def _send(self, extra_body, **body):
        self.sent.append(
            {
                **{k: v for k, v in body.items() if v is not _OMIT},
                **(extra_body or {}),
            }
        )
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"verdict": "yes"}')],
            usage=SimpleNamespace(input_tokens=10, output_tokens=20),
        )


class _Messages0x(_SdkMessages):
    # anthropic 0.79.0
    def create(
        self,
        *,
        max_tokens,
        messages,
        model,
        temperature=_OMIT,
        top_k=_OMIT,
        top_p=_OMIT,
        thinking=_OMIT,
        output_config=_OMIT,
        extra_body=None,
    ):
        return self._send(
            extra_body,
            max_tokens=max_tokens,
            messages=messages,
            model=model,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            thinking=thinking,
            output_config=output_config,
        )


class _Messages1x(_SdkMessages):
    # anthropic 1.0.0 and later: temperature, top_k and top_p were removed
    def create(
        self,
        *,
        max_tokens,
        messages,
        model,
        thinking=_OMIT,
        output_config=_OMIT,
        extra_body=None,
    ):
        return self._send(
            extra_body,
            max_tokens=max_tokens,
            messages=messages,
            model=model,
            thinking=thinking,
            output_config=output_config,
        )


def _fake_anthropic_sdk(version, async_mode):
    messages = (_Messages0x if version.startswith("0.") else _Messages1x)()
    if async_mode:
        create = messages.create

        async def _acreate(**kwargs):
            return create(**kwargs)

        client = SimpleNamespace(messages=SimpleNamespace(create=_acreate))
    else:
        client = SimpleNamespace(messages=messages)
    module = SimpleNamespace(
        __version__=version,
        Anthropic=lambda **kw: client,
        AsyncAnthropic=lambda **kw: client,
    )
    return module, messages


async def _generate(model, async_mode):
    if async_mode:
        return await model.a_generate("prompt", schema=_Verdict)
    return model.generate("prompt", schema=_Verdict)


def _set_test_keys(settings, temperature=None):
    with settings.edit(persist=False):
        settings.ANTHROPIC_API_KEY = "test-key"
        settings.ANTHROPIC_COST_PER_INPUT_TOKEN = 1e-6
        settings.ANTHROPIC_COST_PER_OUTPUT_TOKEN = 1e-6
        settings.TEMPERATURE = temperature


def _temperature_from_argument(settings):
    _set_test_keys(settings)
    return AnthropicModel(model="claude-sonnet-4-6", temperature=0)


def _temperature_from_settings(settings):
    _set_test_keys(settings, temperature=0)
    return AnthropicModel(model="claude-sonnet-4-6")


def _temperature_from_red_team_yaml(settings):
    # The documented red-team YAML spec sets no temperature; load_model
    # defaults it to 0.
    from deepeval.cli.red_team.model_callback import load_model

    _set_test_keys(settings)
    return load_model({"provider": "anthropic", "model": "claude-sonnet-4-6"})


# What reaches the API: 1.x still sends API version 2023-06-01, which takes
# `temperature`; 2.x sends 2026-10-21, which rejects it.
_SENT_TEMPERATURE = {"0.79.0": 0.0, "1.0.0": 0.0, "2.25.0": _OMIT}


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("sdk_version", list(_SENT_TEMPERATURE))
@pytest.mark.parametrize(
    "build_model",
    [
        _temperature_from_argument,
        _temperature_from_settings,
        _temperature_from_red_team_yaml,
    ],
)
@patch("deepeval.models.llms.anthropic_model.require_dependency")
async def test_anthropic_temperature_works_on_every_sdk_major(
    mock_require_dep, settings, build_model, sdk_version, async_mode
):
    module, messages = _fake_anthropic_sdk(sdk_version, async_mode)
    mock_require_dep.return_value = module
    model = build_model(settings)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verdict, _ = await _generate(model, async_mode)
        await _generate(model, async_mode)

    assert verdict.verdict == "yes"
    sent = messages.sent[-1]
    expected = _SENT_TEMPERATURE[sdk_version]
    if expected is _OMIT:
        assert "temperature" not in sent
        assert len(caught) == 1
        assert "temperature" in str(caught[0].message)
    else:
        assert sent["temperature"] == expected
        assert caught == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("sdk_version", list(_SENT_TEMPERATURE))
@patch("deepeval.models.llms.anthropic_model.require_dependency")
async def test_anthropic_top_p_and_top_k_follow_the_sdk_major(
    mock_require_dep, settings, sdk_version, async_mode
):
    module, messages = _fake_anthropic_sdk(sdk_version, async_mode)
    mock_require_dep.return_value = module
    _set_test_keys(settings)
    model = AnthropicModel(
        model="claude-sonnet-4-6",
        generation_kwargs={
            "top_p": 0.9,
            "top_k": 5,
            "extra_body": {"custom": 1},
        },
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await _generate(model, async_mode)

    sent = messages.sent[-1]
    assert sent["custom"] == 1
    if sdk_version == "2.25.0":
        assert "top_p" not in sent and "top_k" not in sent
        assert len(caught) == 1
    else:
        assert (sent["top_p"], sent["top_k"]) == (0.9, 5)
        assert caught == []


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("sdk_version", list(_SENT_TEMPERATURE))
@patch("deepeval.models.llms.anthropic_model.require_dependency")
async def test_anthropic_caller_extra_body_wins_on_every_sdk_major(
    mock_require_dep, settings, sdk_version, async_mode
):
    # The SDK lays `extra_body` over the named arguments, so on 0.x a
    # caller's `extra_body` temperature beats `temperature=`. Keep that.
    module, messages = _fake_anthropic_sdk(sdk_version, async_mode)
    mock_require_dep.return_value = module
    _set_test_keys(settings)
    model = AnthropicModel(
        model="claude-sonnet-4-6",
        temperature=0,
        generation_kwargs={"extra_body": {"temperature": 0.7}},
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await _generate(model, async_mode)

    assert messages.sent[-1]["temperature"] == 0.7
    assert caught == []
