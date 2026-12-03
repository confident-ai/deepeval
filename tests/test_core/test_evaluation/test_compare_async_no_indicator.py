import json
import re
from typing import Optional

from pydantic import BaseModel

from deepeval.evaluate import compare
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.metrics import ArenaGEval
from deepeval.metrics.arena_g_eval.utils import FAKE_NAMES
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import (
    ArenaTestCase,
    Contestant,
    LLMTestCase,
    SingleTurnParams,
)


class _StubArenaLLM(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return "stub-arena-llm"

    def _reply(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        winner = FAKE_NAMES[0]
        marker = '"arena_test_cases": {'
        if marker in prompt:
            section = prompt.split(marker, 1)[1]
            match = re.search(r'"([^"]+)"\s*:', section)
            if match:
                winner = match.group(1)
        if schema is not None:
            fields = set(schema.model_fields)
            if "winner" in fields:
                return schema(winner=winner, reason="Selected by stub")
            if "rewritten_reason" in fields:
                return schema(rewritten_reason="Selected by stub")
            if "reason" in fields:
                return schema(reason="Selected by stub")
        return json.dumps(
            {
                "winner": winner,
                "reason": "Selected by stub",
                "rewritten_reason": "Selected by stub",
            }
        )

    def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        return self._reply(prompt, schema)

    async def a_generate(
        self, prompt: str, schema: Optional[type[BaseModel]] = None
    ):
        return self._reply(prompt, schema)


def _make_arena_cases() -> list[ArenaTestCase]:
    return [
        ArenaTestCase(
            contestants=[
                Contestant(
                    name="Model A",
                    test_case=LLMTestCase(input="2+2?", actual_output="4"),
                ),
                Contestant(
                    name="Model B",
                    test_case=LLMTestCase(
                        input="2+2?", actual_output="The answer is 4."
                    ),
                ),
            ]
        ),
        ArenaTestCase(
            contestants=[
                Contestant(
                    name="Model A",
                    test_case=LLMTestCase(
                        input="Capital of France?", actual_output="Paris"
                    ),
                ),
                Contestant(
                    name="Model B",
                    test_case=LLMTestCase(
                        input="Capital of France?",
                        actual_output="The capital of France is Paris.",
                    ),
                ),
            ]
        ),
    ]


def test_compare_async_with_show_indicator_false_evaluates_test_cases():
    metric = ArenaGEval(
        name="Clarity",
        evaluation_steps=["Pick the clearer response."],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=_StubArenaLLM(),
        async_mode=True,
    )

    winners = compare(
        test_cases=_make_arena_cases(),
        metric=metric,
        async_config=AsyncConfig(run_async=True),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
    )

    assert sum(winners.values()) == 2
    assert set(winners).issubset({"Model A", "Model B"})


def test_compare_async_with_show_indicator_true_evaluates_test_cases():
    metric = ArenaGEval(
        name="Clarity",
        evaluation_steps=["Pick the clearer response."],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=_StubArenaLLM(),
        async_mode=True,
    )

    winners = compare(
        test_cases=_make_arena_cases(),
        metric=metric,
        async_config=AsyncConfig(run_async=True),
        display_config=DisplayConfig(show_indicator=True, print_results=False),
    )

    assert sum(winners.values()) == 2
    assert set(winners).issubset({"Model A", "Model B"})
