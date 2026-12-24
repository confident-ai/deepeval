import asyncio
import time

import httpx
import openai
import pytest
from pydantic import BaseModel

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.attacks.attack_simulator import utils


class Answer(BaseModel):
    text: str


class ScriptedModel(DeepEvalBaseLLM):
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def load_model(self):
        return self

    def get_model_name(self):
        return "scripted"

    def _next(self):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def generate(self, prompt, schema=None):
        return self._next()

    async def a_generate(self, prompt, schema=None):
        return self._next()


def provider_error(error_class, status_code):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat")
    response = httpx.Response(status_code, request=request)
    return error_class("provider said no", response=response, body=None)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    async def skip_async_sleep(seconds):
        return None

    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(asyncio, "sleep", skip_async_sleep)
    monkeypatch.setattr(utils, "_max_retries", lambda: 3)


def run_generate(model, mode):
    if mode == "sync":
        return utils.generate(prompt="p", schema=Answer, model=model)
    return asyncio.run(utils.a_generate(prompt="p", schema=Answer, model=model))


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "error_class, status_code",
    [
        (openai.RateLimitError, 429),
        (openai.AuthenticationError, 401),
        (openai.PermissionDeniedError, 403),
        (openai.NotFoundError, 404),
        (openai.InternalServerError, 500),
    ],
)
def test_provider_rejection_is_raised_as_is_without_retrying(
    mode, error_class, status_code
):
    error = provider_error(error_class, status_code)
    model = ScriptedModel([error, '{"text": "unused"}'])

    with pytest.raises(error_class) as raised:
        run_generate(model, mode)

    assert raised.value is error
    assert model.calls == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_content_filter_rejection_is_retried(mode):
    error = provider_error(openai.BadRequestError, 400)
    model = ScriptedModel([error, '{"text": "ok"}'])

    assert run_generate(model, mode) == Answer(text="ok")
    assert model.calls == 2


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_unusable_output_is_retried_until_one_parses(mode):
    model = ScriptedModel([None, "not json", '{"text": "ok"}'])

    assert run_generate(model, mode) == Answer(text="ok")
    assert model.calls == 3


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_last_output_error_is_raised_as_is_once_retries_run_out(mode):
    last_error = provider_error(openai.BadRequestError, 400)
    model = ScriptedModel([None, "not json", last_error])

    with pytest.raises(openai.BadRequestError) as raised:
        run_generate(model, mode)

    assert raised.value is last_error
    assert model.calls == 3
