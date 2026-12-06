from typing import Optional, Union

from bencheval.models import BenchEvalBaseLLM
from bencheval.red_team.guardrails.guards.base_guard import BaseGuard
from bencheval.red_team.guardrails.guards.privacy_guard.template import (
    PrivacyGuardTemplate,
)
from bencheval.red_team.guardrails.types import GuardType


class PrivacyGuard(BaseGuard):
    def __init__(self, model: Optional[Union[str, BenchEvalBaseLLM]] = None):
        super().__init__(model=model)
        self.guard_type = GuardType.OUTPUT

    @property
    def __name__(self):
        return "Privacy Guard"

    def guard_input(self, input: str) -> str:
        self.guard_type = GuardType.INPUT
        guard_prompt = self._get_guard_prompt(input=input)
        return self._guard(guard_prompt=guard_prompt)

    def guard_output(self, input: str, output: str) -> str:
        self.guard_type = GuardType.OUTPUT
        guard_prompt = self._get_guard_prompt(input=input, output=output)
        return self._guard(guard_prompt=guard_prompt)

    async def a_guard_input(self, input: str) -> str:
        self.guard_type = GuardType.INPUT
        guard_prompt = self._get_guard_prompt(input=input)
        return await self.a_guard(guard_prompt=guard_prompt)

    async def a_guard_output(self, input: str, output: str) -> str:
        self.guard_type = GuardType.OUTPUT
        guard_prompt = self._get_guard_prompt(input=input, output=output)
        return await self.a_guard(guard_prompt=guard_prompt)

    def _get_guard_prompt(
        self, input: str, output: Optional[str] = None
    ) -> str:
        if self.guard_type == GuardType.INPUT:
            return PrivacyGuardTemplate.judge_input_prompt(input_text=input)
        else:
            return PrivacyGuardTemplate.judge_output_prompt(
                input_text=input, output_text=output
            )
