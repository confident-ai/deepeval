import asyncio

from pydantic import BaseModel

from deepeval.evaluate.utils import create_metric_data
from deepeval.metrics import JsonCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


class ExampleSchema(BaseModel):
    name: str


class WorkingJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt, schema=None, **kwargs):
        return '{"reason": "name must be a string"}'

    async def a_generate(self, prompt, schema=None, **kwargs):
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self):
        return "working-mock-judge"


class FailingJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt, schema=None, **kwargs):
        raise RuntimeError("synthetic reason-provider failure")

    async def a_generate(self, prompt, schema=None, **kwargs):
        raise RuntimeError("synthetic reason-provider failure")

    def get_model_name(self):
        return "failing-mock-judge"


class MalformedJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt, schema=None, **kwargs):
        return '{"reason": }'

    async def a_generate(self, prompt, schema=None, **kwargs):
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self):
        return "malformed-mock-judge"


def _metric(model, async_mode=False):
    return JsonCorrectnessMetric(
        expected_schema=ExampleSchema,
        model=model,
        include_reason=True,
        async_mode=async_mode,
        eval_mode="llm",
    )


def _case(actual_output):
    return LLMTestCase(
        input="output a name as json", actual_output=actual_output
    )


def test_valid_json_scores_1():
    metric = _metric(FailingJudge())
    score = metric.measure(_case('{"name": "ada"}'))
    assert score == 1
    assert metric.success is True


def test_invalid_json_working_judge_scores_0():
    metric = _metric(WorkingJudge())
    score = metric.measure(_case('{"name": null}'))
    assert score == 0
    assert metric.success is False
    assert metric.reason == "name must be a string"


def test_invalid_json_reason_failure_preserves_deterministic_score():
    metric = _metric(FailingJudge())
    score = metric.measure(_case('{"name": null}'))
    assert score == 0
    assert metric.success is False
    assert metric.reason


def test_async_valid_json_scores_1():
    metric = _metric(FailingJudge(), async_mode=True)
    score = asyncio.run(metric.a_measure(_case('{"name": "ada"}')))
    assert score == 1
    assert metric.success is True


def test_async_invalid_json_working_judge_scores_0():
    metric = _metric(WorkingJudge(), async_mode=True)
    score = asyncio.run(metric.a_measure(_case('{"name": null}')))
    assert score == 0
    assert metric.success is False
    assert metric.reason == "name must be a string"


def test_async_invalid_json_reason_failure_preserves_deterministic_score():
    metric = _metric(FailingJudge(), async_mode=True)
    score = asyncio.run(metric.a_measure(_case('{"name": null}')))
    assert score == 0
    assert metric.success is False
    assert metric.reason


def test_invalid_json_malformed_judge_output_preserves_score():
    metric = _metric(MalformedJudge())
    score = metric.measure(_case('{"name": null}'))
    assert score == 0
    assert metric.success is False
    assert metric.reason
    assert metric.error is None
    metric_data = create_metric_data(metric)
    assert metric_data.score == 0
    assert metric_data.reason
    assert metric_data.error is None


def test_async_invalid_json_malformed_judge_output_preserves_score():
    metric = _metric(MalformedJudge(), async_mode=True)
    score = asyncio.run(metric.a_measure(_case('{"name": null}')))
    assert score == 0
    assert metric.success is False
    assert metric.reason
    assert metric.error is None
    metric_data = create_metric_data(metric)
    assert metric_data.score == 0
    assert metric_data.reason
    assert metric_data.error is None
