import json

import pytest

from deepeval.metrics import ConversationCompletenessMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, Turn


class JsonJudge(DeepEvalBaseLLM):
    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.judged_intentions = []
        super().__init__("test-judge")

    def load_model(self):
        return None

    def get_model_name(self):
        return "test-judge"

    def generate(self, prompt):
        if "User Intention:\n" not in prompt:
            return json.dumps({"intentions": list(self.verdicts)})
        intention = (
            prompt.split("User Intention:\n", 1)[1].splitlines()[0].strip()
        )
        self.judged_intentions.append(intention)
        return json.dumps({"verdict": self.verdicts[intention]})

    async def a_generate(self, prompt):
        return self.generate(prompt)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("second_verdict", ["no", "unclear"])
def test_conversation_completeness_requires_each_intention_verdict(
    async_mode, second_verdict
):
    intents = {
        "Confirm the return window": "yes",
        "Provide a return label": second_verdict,
    }
    judge = JsonJudge(intents)
    metric = ConversationCompletenessMetric(
        model=judge, include_reason=False, async_mode=async_mode
    )
    case = ConversationalTestCase(
        turns=[
            Turn(
                role="user",
                content="When can I return my order? Please send a label.",
            ),
            Turn(role="assistant", content="You have 30 days to return it."),
        ]
    )

    if second_verdict == "no":
        assert metric.measure(case, _show_indicator=False) == 0.5
    else:
        with pytest.raises(
            ValueError, match="valid verdict for each user intention"
        ):
            metric.measure(case, _show_indicator=False)

    assert judge.judged_intentions == list(intents)
