"""Prompt.hash must name the commit that was pulled, however it was loaded."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from deepeval.confident.api import Endpoints
from deepeval.prompt import Prompt
from deepeval.prompt.api import PromptInterpolationType, PromptType
from deepeval.prompt.prompt import CachedPrompt

PULLED = "pulled-commit"
NEWEST = "newest-commit"


class FakeApi:
    """Label "production" and version "1" point at an older commit."""

    def __init__(self, **_kwargs):
        pass

    def send_request(self, method, endpoint, **_kwargs):
        if endpoint == Endpoints.PROMPTS_COMMITS_ENDPOINT:
            commits = [
                {"id": "2", "hash": NEWEST, "message": "newest"},
                {"id": "1", "hash": PULLED, "message": "released"},
            ]
            return {"commits": commits}, None
        return {
            "id": "prompt-id",
            "hash": PULLED,
            "version": "1",
            "label": "production",
            "text": "Hi {name}",
            "type": "TEXT",
            "interpolationType": "FSTRING",
        }, None


class OfflineApi(FakeApi):
    """Prompt pulls fail; the commit list still answers."""

    def send_request(self, method, endpoint, **kwargs):
        if endpoint != Endpoints.PROMPTS_COMMITS_ENDPOINT:
            raise ConnectionError("offline")
        return super().send_request(method, endpoint, **kwargs)


def _cached_prompt():
    return CachedPrompt(
        alias="example",
        version="1",
        label="production",
        hash=PULLED,
        template="Hi {name}",
        messages_template=None,
        prompt_id="prompt-id",
        type=PromptType.TEXT,
        interpolation_type=PromptInterpolationType.FSTRING,
        model_settings=None,
        output_type=None,
        output_schema=None,
    )


@pytest.mark.parametrize(
    "target", [{"label": "production"}, {"version": "1"}, {"branch": "main"}]
)
@pytest.mark.parametrize("api", [FakeApi, OfflineApi])
def test_hash_after_loading_from_cache(target, api):
    prompt = Prompt(alias="example")
    with patch("deepeval.prompt.prompt.Api", api), patch.object(
        prompt, "_read_from_cache", return_value=_cached_prompt()
    ):
        prompt.pull(
            refresh=None,
            # Offline, the cache is only reached through the fallback.
            default_to_cache=api is FakeApi,
            fallback_to_cache=True,
            **target,
        )
        assert prompt.text_template == "Hi {name}"
        assert prompt.hash == PULLED


@pytest.mark.parametrize(
    ("group", "target"),
    [("label", {"label": "production"}), ("version", {"version": "1"})],
)
def test_hash_after_a_background_refresh(group, target):
    prompt = Prompt(alias="example")
    prompt._refresh_map = {group: {next(iter(target.values())): 60}}

    async def poll_once():
        with patch(
            "deepeval.prompt.prompt.asyncio.sleep",
            new=AsyncMock(side_effect=[None, asyncio.CancelledError]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await prompt.poll(**target)

    with patch("deepeval.prompt.prompt.Api", FakeApi), patch.object(
        prompt, "_write_to_cache"
    ):
        asyncio.run(poll_once())
        assert prompt.text_template == "Hi {name}"
        assert prompt.hash == PULLED
