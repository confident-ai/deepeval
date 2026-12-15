import asyncio
import json

import pytest
from pydantic import ValidationError

from deepeval.evaluate.configs import CacheConfig, DisplayConfig, ErrorConfig
from deepeval.evaluate.execute import a_execute_test_cases
from deepeval.metrics import ConversationalGEval, GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MultiTurnParams,
    SingleTurnParams,
    Turn,
)
from deepeval.test_run import TestRunManager as RunManager
from deepeval.test_run.cache import global_test_run_cache_manager


class _Judge(DeepEvalBaseLLM):
    def __init__(self, first_failure=None, raw_json=False):
        self.first_failure = first_failure
        self.raw_json = raw_json
        self.step_calls = 0
        self.score_prompts = []
        super().__init__(model="recording-judge")

    def load_model(self):
        return None

    def get_model_name(self):
        return "recording-judge"

    def generate(self, prompt, schema=None):
        raise AssertionError("Expected the async judge")

    async def a_generate(self, prompt, schema=None, **kwargs):
        if "steps" in schema.model_fields:
            self.step_calls += 1
            attempt = self.step_calls
            await asyncio.sleep(0)
            if attempt == 1 and self.first_failure == "exception":
                raise RuntimeError("Step generation failed")
            if attempt == 1 and self.first_failure == "empty_steps":
                return '{"steps": []}' if self.raw_json else schema(steps=[])
            if attempt == 1 and self.first_failure == "string_steps":
                return '{"steps": "Check refund eligibility"}'
            if attempt == 1 and self.first_failure == "non_string_steps":
                return '{"steps": [123]}'
            if attempt == 1 and self.first_failure == "non_sequence_steps":
                return '{"steps": 123}'
            steps = [f"Check refund eligibility #{attempt}"]
            if self.raw_json:
                return json.dumps({"steps": steps})
            return schema(steps=steps)
        self.score_prompts.append(prompt)
        return schema(score=8 if "eligible" in prompt else 2, reason="Checked")


@pytest.fixture(autouse=True)
def _disable_disk_cache(monkeypatch):
    monkeypatch.setattr(
        global_test_run_cache_manager, "disable_write_cache", True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("conversational", [False, True])
async def test_async_geval_shares_steps_but_not_scores(conversational):
    judge = _Judge()
    answers = ["You are eligible.", "No refunds."]
    if conversational:
        metric_type = ConversationalGEval
        params = [MultiTurnParams.CONTENT]
        cases = [
            ConversationalTestCase(
                turns=[
                    Turn(role="user", content="Can I get a refund?"),
                    Turn(role="assistant", content=answer),
                ]
            )
            for answer in answers
        ]
    else:
        metric_type = GEval
        params = [SingleTurnParams.ACTUAL_OUTPUT]
        cases = [
            LLMTestCase(input="Can I get a refund?", actual_output=answer)
            for answer in answers
        ]
    metric = metric_type(
        name="Refunds",
        criteria="Allow refunds.",
        evaluation_params=params,
        model=judge,
    )
    for run in (1, 2):
        judge.score_prompts.clear()
        results = await a_execute_test_cases(
            cases,
            [metric],
            cache_config=CacheConfig(write_cache=False),
            display_config=DisplayConfig(show_indicator=False),
            test_run_manager=RunManager(),
        )
        assert judge.step_calls == run
        assert len(judge.score_prompts) == 2
        assert all(
            f"Check refund eligibility #{run}" in prompt
            for prompt in judge.score_prompts
        )
        assert sorted(r.metrics_data[0].score for r in results) == [0.2, 0.8]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_failure", "raw_json"),
    [
        ("exception", False),
        ("empty_steps", False),
        ("empty_steps", True),
        ("string_steps", True),
        ("non_string_steps", True),
        ("non_sequence_steps", True),
    ],
)
async def test_ignored_step_failure_does_not_poison_other_cases(
    first_failure, raw_json
):
    judge = _Judge(first_failure, raw_json=raw_json)
    metric = GEval(
        name="Refunds",
        criteria="Allow refunds.",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
    )
    cases = [
        LLMTestCase(input=str(i), actual_output="You are eligible.")
        for i in range(3)
    ]
    results = await a_execute_test_cases(
        cases,
        [metric],
        cache_config=CacheConfig(write_cache=False),
        display_config=DisplayConfig(show_indicator=False),
        error_config=ErrorConfig(ignore_errors=True),
        test_run_manager=RunManager(),
    )
    assert judge.step_calls == 2
    assert len(judge.score_prompts) == 2
    assert all(
        "Check refund eligibility #2" in prompt
        for prompt in judge.score_prompts
    )
    assert sorted(result.success for result in results) == [False, True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_failure", ["string_steps", "non_string_steps", "non_sequence_steps"]
)
async def test_invalid_raw_json_steps_raise_validation_error(first_failure):
    judge = _Judge(first_failure, raw_json=True)
    metric = GEval(
        name="Refunds",
        criteria="Allow refunds.",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
    )
    with pytest.raises(ValidationError):
        await a_execute_test_cases(
            [LLMTestCase(input="0", actual_output="You are eligible.")],
            [metric],
            cache_config=CacheConfig(write_cache=False),
            display_config=DisplayConfig(show_indicator=False),
            test_run_manager=RunManager(),
        )
    assert judge.step_calls == 1
