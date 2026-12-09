"""TurnFaithfulnessMetric must write each window's reason with the async judge
call when it runs asynchronously.

The async path used to call the sync `_get_interaction_score_and_reason`, so
every window's reason went through `model.generate()` inside the running event
loop. A judge whose `generate()` runs its async client through
`safe_asyncio_run`, as AmazonBedrockModel does, then failed with
"RuntimeError: This event loop is already running", and every other judge
blocked the loop for the length of the call.

These tests use a stub judge, so they run without an LLM provider API key.
"""

import json

from deepeval.metrics import TurnFaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.models.llms.utils import safe_asyncio_run
from deepeval.test_case import ConversationalTestCase, Turn

WINDOW_REASON = "No contradictions were found."
FINAL_REASON = "Every claim is supported by the retrieval context."


class _FakeJudge(DeepEvalBaseLLM):
    """Answers each TurnFaithfulness prompt by the schema it asks for."""

    def __init__(self, *, sync_through_async_client: bool = False):
        # Like AmazonBedrockModel, optionally run the async call from
        # generate() via safe_asyncio_run.
        self.sync_through_async_client = sync_through_async_client
        self.sync_calls = 0
        self.async_calls = 0
        self.reason_prompts = []
        super().__init__(model="fake-turn-faithfulness-judge")

    def load_model(self):
        return self

    def _reply(self, prompt: str, schema=None) -> str:
        fields = getattr(schema, "model_fields", {})
        if "truths" in fields:
            return json.dumps({"truths": ["The Eiffel Tower is in Paris."]})
        if "claims" in fields:
            return json.dumps({"claims": ["The Eiffel Tower is in Paris."]})
        if "verdicts" in fields:
            return json.dumps(
                {"verdicts": [{"verdict": "yes", "reason": None}]}
            )
        self.reason_prompts.append(prompt)
        if "contradictions extracted from verdicts" in prompt:
            return json.dumps({"reason": WINDOW_REASON})
        return json.dumps({"reason": FINAL_REASON})

    def generate(self, prompt: str, schema=None):
        self.sync_calls += 1
        if self.sync_through_async_client:
            return safe_asyncio_run(self._async_client(prompt, schema))
        return self._reply(prompt, schema=schema)

    async def a_generate(self, prompt: str, schema=None):
        self.async_calls += 1
        return await self._async_client(prompt, schema)

    async def _async_client(self, prompt: str, schema=None):
        return self._reply(prompt, schema=schema)

    def get_model_name(self) -> str:
        return "fake-turn-faithfulness-judge"


def _rag_convo() -> ConversationalTestCase:
    return ConversationalTestCase(
        turns=[
            Turn(role="user", content="Where is the Eiffel Tower?"),
            Turn(
                role="assistant",
                content="The Eiffel Tower is in Paris.",
                retrieval_context=["The Eiffel Tower is in Paris."],
            ),
            Turn(role="user", content="And which city is that in again?"),
            Turn(
                role="assistant",
                content="It is in Paris.",
                retrieval_context=["The Eiffel Tower is in Paris."],
            ),
        ]
    )


def test_async_measure_does_not_call_the_sync_judge():
    model = _FakeJudge(sync_through_async_client=True)
    metric = TurnFaithfulnessMetric(model=model, async_mode=True)

    score = metric.measure(_rag_convo(), _show_indicator=False)

    assert score == 1.0
    assert metric.success is True
    assert metric.reason == FINAL_REASON
    assert model.sync_calls == 0
    # Two windows, each with a reason, plus the final reason.
    assert len(model.reason_prompts) == 3


async def test_a_measure_writes_window_reasons_with_the_async_judge():
    model = _FakeJudge(sync_through_async_client=True)
    metric = TurnFaithfulnessMetric(model=model)

    score = await metric.a_measure(_rag_convo(), _show_indicator=False)

    assert score == 1.0
    assert metric.reason == FINAL_REASON
    assert model.sync_calls == 0
    assert f"Reason: {WINDOW_REASON}" in metric.verbose_logs


def test_sync_measure_gives_the_same_result_without_the_async_judge():
    model = _FakeJudge()
    metric = TurnFaithfulnessMetric(model=model, async_mode=False)

    score = metric.measure(_rag_convo(), _show_indicator=False)

    assert score == 1.0
    assert metric.reason == FINAL_REASON
    assert model.async_calls == 0
    assert f"Reason: {WINDOW_REASON}" in metric.verbose_logs
