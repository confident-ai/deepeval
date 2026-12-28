"""Exercise the Hindi example with scripted responses, without a live judge."""

import json

import pytest

from deepeval.metrics import FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from examples.rag_evaluation.hindi_faithfulness import HindiFaithfulnessTemplate


FACTS = ["पुस्तकालय सुबह ९ बजे खुलता है।", "प्रवेश निःशुल्क है।"]
CLAIMS = ["पुस्तकालय सुबह 9 बजे खुलता है।", "प्रवेश शुल्क ₹20 है।", "पार्किंग उपलब्ध है।"]
CONTRADICTION = "स्रोत के अनुसार प्रवेश निःशुल्क है।"
UNMENTIONED = "स्रोत में पार्किंग का ज़िक्र नहीं है।"


class ScriptedJudge(DeepEvalBaseLLM):
    def __init__(self, structured):
        self.structured = structured
        self.prompts = {}
        super().__init__(model="scripted")

    def load_model(self):
        return None

    def get_model_name(self):
        return "scripted"

    def generate(self, prompt, schema):
        responses = {
            "Truths": {"truths": FACTS},
            "Claims": {"claims": CLAIMS},
            "Verdicts": {
                "verdicts": [
                    {"verdict": "yes"},
                    {"verdict": "no", "reason": CONTRADICTION},
                    {"verdict": "borderline", "reason": UNMENTIONED},
                ]
            },
            "FaithfulnessScoreReason": {"reason": CONTRADICTION},
        }
        self.prompts[schema.__name__] = prompt
        data = responses[schema.__name__]
        if self.structured:
            return schema(**data)
        return json.dumps(data, ensure_ascii=False)

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


@pytest.mark.parametrize("structured", [True, False], ids=["schema", "json"])
@pytest.mark.parametrize("penalize, expected", [(False, 2 / 3), (True, 1 / 3)])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_hindi_faithfulness(structured, penalize, expected, asynchronous):
    judge = ScriptedJudge(structured)
    case = LLMTestCase(
        input="पुस्तकालय की क्या सुविधाएँ हैं?",
        retrieval_context=FACTS,
        actual_output=" ".join(CLAIMS),
    )
    metric = FaithfulnessMetric(
        model=judge,
        eval_mode="llm",
        evaluation_template=HindiFaithfulnessTemplate,
        async_mode=asynchronous,
        penalize_ambiguous_claims=penalize,
    )

    if asynchronous:
        score = await metric.a_measure(case)
    else:
        score = metric.measure(case)

    assert score == pytest.approx(expected)
    assert metric.reason == CONTRADICTION
    prompts = judge.prompts
    assert "स्रोत में दिए गए" in prompts["Truths"]
    assert all(fact in prompts["Truths"] for fact in FACTS)
    assert "उत्तर में किए गए" in prompts["Claims"]
    assert case.actual_output in prompts["Claims"]
    assert json.dumps(CLAIMS, ensure_ascii=False) in prompts["Verdicts"]
    assert all(fact in prompts["Verdicts"] for fact in FACTS)
    for label in ("yes", "no", "borderline"):
        assert f'"{label}"' in prompts["Verdicts"]
    reason_prompt = prompts["FaithfulnessScoreReason"]
    assert f"स्कोर: {expected:.2f}" in reason_prompt
    assert CONTRADICTION in reason_prompt
    assert (UNMENTIONED in reason_prompt) == penalize
