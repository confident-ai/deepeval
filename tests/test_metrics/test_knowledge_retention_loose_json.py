import json
from deepeval.metrics import KnowledgeRetentionMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, Turn


class _LooseJsonModel(DeepEvalBaseLLM):
    def __init__(self, responses):
        self._responses = list(responses)
        self._idx = 0
        super().__init__(model="stub-loose")

    def load_model(self):
        return self

    def get_model_name(self):
        return "stub-loose"

    def generate(self, prompt, schema=None):
        resp = self._responses[self._idx]
        self._idx += 1
        return resp

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema=schema)


def _turns():
    return [
        Turn(role="user", content="My favorite color is blue."),
        Turn(role="assistant", content="Got it, blue!"),
        Turn(role="user", content="What is my favorite color?"),
        Turn(role="assistant", content="Your favorite color is blue."),
    ]


def test_knowledge_retention_survives_none_verdicts_and_extra_keys_sync():
    # Knowledges for all user turns, then verdicts for all assistant turns, then reason.
    responses = [
        json.dumps({"data": {"favorite_color": "blue"}}),
        json.dumps({"data": {}}),
        json.dumps({"verdict": "maybe", "reason": "unclear"}),
        json.dumps({"verdict": "no", "reason": "remembered", "extra_key": 1}),
        json.dumps({"reason": "Retained knowledge well."}),
    ]
    metric = KnowledgeRetentionMetric(
        model=_LooseJsonModel(responses), async_mode=False
    )
    tc = ConversationalTestCase(turns=_turns())
    score = metric.measure(tc, _show_indicator=False)
    assert score == 1.0
    assert metric.reason == "Retained knowledge well."


async def test_knowledge_retention_survives_none_verdicts_and_extra_keys_async():
    responses = [
        json.dumps({"data": {"favorite_color": "blue"}}),
        json.dumps({"data": {}}),
        json.dumps({"verdict": "invalid", "reason": "unclear"}),
        json.dumps({"verdict": "yes", "reason": "forgot", "extra_key": True}),
        json.dumps({"reason": "Missed one fact."}),
    ]
    metric = KnowledgeRetentionMetric(
        model=_LooseJsonModel(responses), async_mode=True
    )
    tc = ConversationalTestCase(turns=_turns())
    score = await metric.a_measure(tc, _show_indicator=False)
    assert score == 0.0
    assert metric.reason == "Missed one fact."
