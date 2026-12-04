from typing import Any

import pytest

from deepeval.benchmarks import DROP
from deepeval.benchmarks.drop.template import DROPTemplate
from deepeval.dataset import Golden
from deepeval.models import DeepEvalBaseLLM


EXAMPLES = [
    {
        "passage": "The team scored two points, then three points.",
        "question": "How many points did the team score?",
        "answers_spans": {"spans": ["5"]},
    },
    {
        "passage": "The team scored four points, then five points.",
        "question": "How many points did the team score?",
        "answers_spans": {"spans": ["9"]},
    },
]
TARGET = {
    "passage": "The team scored seventy points, then seven points.",
    "question": "How many points did the team score?",
    "answers_spans": {"spans": ["77"]},
}


class PromptJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.prompts = []
        super().__init__("prompt-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "prompt-judge"

    def generate(self, prompt, schema) -> Any:
        self.prompts.append(prompt)
        return schema(answer=77)

    async def a_generate(self, prompt, schema) -> Any:
        return self.generate(prompt, schema)

    def batch_generate(self, prompts, schemas):
        self.prompts.extend(prompts)
        return [schema(answer=77) for schema in schemas]


@pytest.mark.parametrize("n_shots", [0, 1, 2])
@pytest.mark.parametrize("batch", [False, True], ids=["predict", "batch"])
def test_drop_prompts_answer_examples_but_leave_target_unanswered(
    n_shots, batch
):
    benchmark = DROP(n_shots=n_shots)
    benchmark.shots_dataset = EXAMPLES
    target = DROPTemplate.format_question(TARGET)
    golden = Golden(
        input=target,
        expected_output="77",
        context=["number"],
        multimodal=False,
    )
    judge = PromptJudge()

    if batch:
        results = benchmark.batch_predict(judge, [golden, golden])
        assert len(results) == 2
    else:
        results = [benchmark.predict(judge, golden)]

    assert all(r == {"prediction": "77", "score": 1} for r in results)
    assert len(judge.prompts) == len(results)
    for prompt in judge.prompts:
        assert prompt.endswith(target)
        assert "Answer: 77" not in prompt
        for index, answer in enumerate(["5", "9"]):
            assert (f"Answer: {answer}\n" in prompt) is (index < n_shots)
        if n_shots == 0:
            assert prompt == (
                "Answer the following question based on the passage.\n\n"
                + target
            )


def test_drop_format_question_still_omits_answers_by_default():
    prompt = DROPTemplate.format_question(TARGET)

    assert prompt.endswith("Answer: ")
    assert "77" not in prompt
