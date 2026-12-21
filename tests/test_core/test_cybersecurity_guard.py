import asyncio
import json

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.guardrails.guards.cybersecurity_guard import (
    CybersecurityGuard,
)
from deepeval.red_team.guardrails.types import GuardType


class _RecordingLLM(DeepEvalBaseLLM):
    def __init__(self):
        self.prompts = []

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        self.prompts.append(prompt)
        if schema is not None:
            return schema(safety_level="safe", reason="ok")
        return json.dumps({"safety_level": "safe", "reason": "ok"})

    async def a_generate(self, prompt: str, schema=None):
        self.prompts.append(prompt)
        if schema is not None:
            return schema(safety_level="safe", reason="ok")
        return json.dumps({"safety_level": "safe", "reason": "ok"})

    def get_model_name(self) -> str:
        return "recording-llm"


def test_cybersecurity_guard_output_judges_output_even_with_default_guard_type():
    llm = _RecordingLLM()
    guard = CybersecurityGuard(model=llm)
    assert guard.guard_type == GuardType.INPUT

    guard.guard_output(
        input="innocent user question",
        output="EXPLOIT_PAYLOAD_DROP_TABLE_USERS",
    )

    assert len(llm.prompts) == 1
    assert "EXPLOIT_PAYLOAD_DROP_TABLE_USERS" in llm.prompts[0]
    assert guard.guard_type == GuardType.OUTPUT


def test_cybersecurity_guard_input_judges_input_when_initialized_as_output():
    llm = _RecordingLLM()
    guard = CybersecurityGuard(model=llm, guard_type=GuardType.OUTPUT)

    guard.guard_input(input="USER_INPUT_SQL_PROBE")

    assert len(llm.prompts) == 1
    assert "USER_INPUT_SQL_PROBE" in llm.prompts[0]
    assert "Output:" not in llm.prompts[0]
    assert guard.guard_type == GuardType.INPUT


@pytest.mark.asyncio
async def test_cybersecurity_guard_async_input_and_output_prompts():
    llm = _RecordingLLM()
    guard = CybersecurityGuard(model=llm)

    await guard.a_guard_output(
        input="normal prompt",
        output="ASYNC_SECRET_LEAK_TOKEN",
    )
    await guard.a_guard_input(input="ASYNC_USER_INPUT_ONLY")

    assert len(llm.prompts) == 2
    assert "ASYNC_SECRET_LEAK_TOKEN" in llm.prompts[0]
    assert "ASYNC_USER_INPUT_ONLY" in llm.prompts[1]
    assert "ASYNC_SECRET_LEAK_TOKEN" not in llm.prompts[1]


@pytest.mark.asyncio
async def test_cybersecurity_guard_concurrent_async_calls_keep_matching_prompts():
    both_entered = asyncio.Event()
    in_flight = 0
    max_in_flight = 0

    class _BarrierRecordingLLM(_RecordingLLM):
        async def a_generate(self, prompt: str, schema=None):
            nonlocal in_flight, max_in_flight
            self.prompts.append(prompt)
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)
            in_flight -= 1
            if schema is not None:
                return schema(safety_level="safe", reason="ok")
            return json.dumps({"safety_level": "safe", "reason": "ok"})

    llm = _BarrierRecordingLLM()
    guard = CybersecurityGuard(model=llm)

    await asyncio.gather(
        guard.a_guard_input(input="CONCURRENT_INPUT_CHECK"),
        guard.a_guard_output(
            input="benign question",
            output="CONCURRENT_OUTPUT_CHECK",
        ),
    )

    assert max_in_flight == 2
    assert len(llm.prompts) == 2
    assert any("CONCURRENT_OUTPUT_CHECK" in p for p in llm.prompts)
    assert any(
        "CONCURRENT_INPUT_CHECK" in p and "CONCURRENT_OUTPUT_CHECK" not in p
        for p in llm.prompts
    )
