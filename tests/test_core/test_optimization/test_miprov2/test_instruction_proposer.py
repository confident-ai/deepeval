import json

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.optimizer.algorithms.miprov2.proposer import InstructionProposer
from deepeval.optimizer.algorithms.miprov2.proposer.schema import (
    DatasetSummarySchema,
)
from deepeval.prompt import Prompt, PromptMessage


class _ExampleModel(DeepEvalBaseLLM):
    """Follow the response format shown in the proposal request."""

    def load_model(self):
        return None

    def get_model_name(self):
        return "example-model"

    def generate(self, prompt, schema=None):
        if schema is DatasetSummarySchema:
            return schema(summary="Classify sentiment.")

        example = prompt.rsplit("Example JSON:", 1)[1].lstrip()
        response, _ = json.JSONDecoder().raw_decode(example)
        self.revision = response["revised_instruction"]
        return schema(**response)

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("messages", [False, True], ids=["text", "messages"])
async def test_proposal_keeps_prompt_format(use_async, messages):
    model = _ExampleModel()
    proposer = InstructionProposer(optimizer_model=model, random_state=0)
    template = "Classify {input}"
    if messages:
        prompt = Prompt(
            messages_template=[PromptMessage(role="user", content=template)]
        )
    else:
        prompt = Prompt(text_template=template)

    if use_async:
        candidates = await proposer.a_propose(prompt, [], num_candidates=2)
    else:
        candidates = proposer.propose(prompt, [], num_candidates=2)

    original, revised = candidates
    assert original is prompt
    assert revised.type == prompt.type
    if messages:
        assert isinstance(model.revision, list)
        assert revised.messages_template == [
            PromptMessage(**message) for message in model.revision
        ]
    else:
        assert isinstance(model.revision, str)
        assert revised.text_template == model.revision
