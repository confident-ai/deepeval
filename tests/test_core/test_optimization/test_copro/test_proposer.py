import asyncio

from deepeval.models import DeepEvalBaseLLM
from deepeval.optimizer.algorithms.copro.proposer import COPROProposer
from deepeval.prompt import Prompt
from deepeval.prompt.api import PromptMessage


class _FormatAwareFakeModel(DeepEvalBaseLLM):
    """Offline model that returns the exact format requested by the prompt."""

    def __init__(self):
        self.asked_for_messages: list[bool] = []
        super().__init__()

    def load_model(self):
        return self

    def get_model_name(self):
        return "fake"

    def generate(self, prompt, schema):
        if "guidelines" in schema.model_fields:
            return schema(guidelines=["Be concise"])
        wants_messages = "JSON array of message objects" in prompt
        self.asked_for_messages.append(wants_messages)
        revised = (
            [{"role": "system", "content": "Answer briefly."}]
            if wants_messages
            else "Answer briefly."
        )
        return schema(thought_process="...", revised_prompt=revised)

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


def test_a_propose_from_history_requests_message_array_for_list_prompt():
    prompt = Prompt(
        alias="demo",
        messages_template=[PromptMessage(role="system", content="Answer.")],
    )
    history = [(prompt, 0.5, "Too long")]
    model = _FormatAwareFakeModel()
    proposer = COPROProposer(optimizer_model=model)

    candidates = asyncio.run(
        proposer.a_propose_from_history(prompt, history, 1)
    )

    assert model.asked_for_messages == [True]
    assert len(candidates) == 1
    assert candidates[0].messages_template == [
        PromptMessage(role="system", content="Answer briefly.")
    ]


def test_a_propose_from_history_requests_string_for_text_prompt():
    prompt = Prompt(alias="demo", text_template="Answer.")
    history = [(prompt, 0.5, "Too long")]
    model = _FormatAwareFakeModel()
    proposer = COPROProposer(optimizer_model=model)

    candidates = asyncio.run(
        proposer.a_propose_from_history(prompt, history, 1)
    )

    assert model.asked_for_messages == [False]
    assert len(candidates) == 1
    assert candidates[0].text_template == "Answer briefly."
