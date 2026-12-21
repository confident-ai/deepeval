import json

import pytest

from deepeval.benchmarks.squad.squad import SQuAD
from deepeval.dataset import Golden
from deepeval.scorer import Scorer


class PredictionModel:
    def generate(self, prompt, schema):
        assert "Expected Output:" not in prompt
        return schema(answer="2006")

    def batch_generate(self, prompts, schemas):
        return [
            self.generate(prompt, schema)
            for prompt, schema in zip(prompts, schemas)
        ]


class Judge:
    def __init__(self, answer, transport):
        self.answer = answer
        self.transport = transport

    def generate(self, prompt, schema=None):
        assert "Expected Output: 2006" in prompt
        if self.transport == "json":
            if schema is not None:
                raise TypeError("Schema argument is unsupported")
            return json.dumps({"answer": self.answer})
        result = schema(answer=self.answer)
        return (result, 0) if self.transport == "native" else result


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("transport", ["native", "schema", "json"])
@pytest.mark.parametrize("answer", [0, 1, 2])
def test_squad_uses_only_binary_judge_scores(batch, transport, answer):
    benchmark = SQuAD.__new__(SQuAD)
    benchmark.n_shots = 0
    benchmark.scorer = Scorer()
    benchmark.evaluation_model = Judge(answer, transport)
    benchmark.using_native_evaluation_model = transport == "native"
    golden = Golden(
        input="When did the event take place?", expected_output="2006"
    )
    model = PredictionModel()

    def predict():
        if batch:
            return benchmark.batch_predict(model, [golden])[0]
        return benchmark.predict(model, golden)

    if answer == 2:
        with pytest.raises(ValueError, match="SQuAD judge must return 0 or 1"):
            predict()
    else:
        assert predict()["score"] == answer
