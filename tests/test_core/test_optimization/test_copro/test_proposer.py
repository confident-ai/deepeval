from __future__ import annotations

import asyncio

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.optimizer.algorithms.copro.proposer import COPROProposer
from deepeval.prompt import Prompt, PromptMessage


class _FormatFollowingModel(DeepEvalBaseLLM):
    """Offline model that replies in whichever format the request asks for."""

    def load_model(self):
        return self

    def get_model_name(self):
        return "format-following-model"

    def generate(self, prompt, schema):
        if "guidelines" in schema.model_fields:
            return schema(guidelines=["Be concise"])
        if "JSON array of message objects" in prompt:
            revised = [{"role": "system", "content": "Answer briefly."}]
        else:
            revised = "Answer briefly."
        return schema(thought_process="shorter", revised_prompt=revised)

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


def _propose_from_history(prompt: Prompt, async_mode: bool) -> list[Prompt]:
    proposer = COPROProposer(optimizer_model=_FormatFollowingModel())
    history = [(prompt, 0.5, "Too long")]
    if async_mode:
        return asyncio.run(proposer.a_propose_from_history(prompt, history, 1))
    return proposer.propose_from_history(prompt, history, 1)


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_propose_from_history_keeps_message_prompts(async_mode: bool) -> None:
    prompt = Prompt(
        messages_template=[PromptMessage(role="system", content="Answer.")]
    )

    candidates = _propose_from_history(prompt, async_mode)

    assert [c.messages_template for c in candidates] == [
        [PromptMessage(role="system", content="Answer briefly.")]
    ]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_propose_from_history_keeps_text_prompts(async_mode: bool) -> None:
    prompt = Prompt(text_template="Answer.")

    candidates = _propose_from_history(prompt, async_mode)

    assert [c.text_template for c in candidates] == ["Answer briefly."]
