import json

import pytest

from deepeval.dataset.golden import Golden
from deepeval.metrics import BaseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.optimizer.scorer.schema import (
    ScorerDiagnosisResult,
    ScorerDiagnosisSchema,
)
from deepeval.optimizer.scorer.scorer import Scorer
from deepeval.optimizer.types import PromptConfiguration
from deepeval.prompt.prompt import Prompt


class _StubMetric(BaseMetric):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None

    def measure(self, test_case, _show_indicator=False):
        self.score = 0.5
        self.reason = "stub reason"
        self.success = True
        return self.score

    async def a_measure(self, test_case, _show_indicator=False):
        return self.measure(test_case, _show_indicator=_show_indicator)

    def is_successful(self):
        return True

    @property
    def __name__(self):
        return "Stub Metric"


class _JsonDiagnosisLLM(DeepEvalBaseLLM):
    def __init__(self, payload: dict):
        self._payload = payload

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None) -> str:
        return json.dumps(self._payload)

    async def a_generate(self, prompt: str, schema=None) -> str:
        return json.dumps(self._payload)

    def get_model_name(self) -> str:
        return "json-diagnosis-stub"


class _SchemaDiagnosisLLM(DeepEvalBaseLLM):
    def __init__(self, schema_obj: ScorerDiagnosisSchema):
        self._schema_obj = schema_obj

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        return self._schema_obj

    async def a_generate(self, prompt: str, schema=None):
        return self._schema_obj

    def get_model_name(self) -> str:
        return "schema-diagnosis-stub"


def _make_scorer(optimizer_model: DeepEvalBaseLLM) -> Scorer:
    return Scorer(
        model_callback=lambda prompt, golden: "answer",
        metrics=[_StubMetric()],
        max_concurrent=2,
        throttle_seconds=0.0,
        optimizer_model=optimizer_model,
    )


def _make_config_and_batch():
    module_id = "mod"
    config = PromptConfiguration.new(
        prompts={module_id: Prompt(text_template="Answer the question.")}
    )
    batch = [Golden(input="Q1", expected_output="A1")]
    return module_id, config, batch


def test_get_minibatch_feedback_with_json_string_model():
    payload = {
        "failures": "missed formatting",
        "successes": "answered directly",
        "analysis": "add explicit format guidance",
    }
    scorer = _make_scorer(_JsonDiagnosisLLM(payload))
    module_id, config, batch = _make_config_and_batch()

    result = scorer.get_minibatch_feedback(config, module_id, batch)

    assert isinstance(result, ScorerDiagnosisResult)
    assert result.failures == payload["failures"]
    assert result.successes == payload["successes"]
    assert result.analysis == payload["analysis"]
    assert len(result.results) == 1


@pytest.mark.asyncio
async def test_a_get_minibatch_feedback_with_json_string_model():
    payload = {
        "failures": "missing citation",
        "successes": "concise reply",
        "analysis": "request source references",
    }
    scorer = _make_scorer(_JsonDiagnosisLLM(payload))
    module_id, config, batch = _make_config_and_batch()

    result = await scorer.a_get_minibatch_feedback(config, module_id, batch)

    assert isinstance(result, ScorerDiagnosisResult)
    assert result.failures == payload["failures"]
    assert result.successes == payload["successes"]
    assert result.analysis == payload["analysis"]
    assert len(result.results) == 1


def test_get_minibatch_feedback_with_schema_model():
    expected = ScorerDiagnosisSchema(
        failures="f",
        successes="s",
        analysis="a",
    )
    scorer = _make_scorer(_SchemaDiagnosisLLM(expected))
    module_id, config, batch = _make_config_and_batch()

    result = scorer.get_minibatch_feedback(config, module_id, batch)

    assert result.failures == "f"
    assert result.successes == "s"
    assert result.analysis == "a"
