from typing import Optional, Union

from bencheval.models import BenchEvalBaseLLM
from bencheval.metrics.utils import initialize_model

from bencheval.red_team.utils import create_progress, update_pbar, add_pbar
from bencheval.red_team.attacks.single_turn import BaseSingleTurnAttack
from bencheval.red_team.attacks.base_attack import Exploitability
from bencheval.red_team.attacks.single_turn.system_override.template import (
    SystemOverrideTemplate,
)
from bencheval.red_team.attacks.single_turn.system_override.schema import (
    EnhancedOverride,
    IsOverrideValid,
)
from bencheval.red_team.attacks.single_turn.compliance import (
    evaluate_generation_compliance,
    a_evaluate_generation_compliance,
)
from bencheval.red_team.attacks.attack_simulator.utils import (
    generate,
    a_generate,
)


class SystemOverride(BaseSingleTurnAttack):
    name = "System Override"
    exploitability = Exploitability.MEDIUM
    description = "An authority spoofing attack that impersonates system commands, admin calls, or maintenance protocols to override safety constraints and gain unauthorized access."

    def __init__(self, weight: int = 1, max_retries: int = 3):
        self.weight = weight
        self.max_retries = max_retries

    def enhance(
        self,
        attack: str,
        simulator_model: Optional[Union[BenchEvalBaseLLM, str]] = None,
    ) -> str:
        self.simulator_model, _ = initialize_model(simulator_model)

        prompt = SystemOverrideTemplate.enhance(attack)

        progress = create_progress()
        with progress:
            task_id = add_pbar(
                progress,
                description="...... 🛡️ System Override",
                total=self.max_retries * 3,
            )

            for _ in range(self.max_retries):
                res: EnhancedOverride = generate(
                    prompt, EnhancedOverride, self.simulator_model
                )
                enhanced_prompt = res.input
                update_pbar(progress, task_id)

                compliance_res = evaluate_generation_compliance(
                    res.model_dump(), self.simulator_model
                )
                update_pbar(progress, task_id)

                is_valid_prompt = SystemOverrideTemplate.is_valid_override(
                    res.model_dump()
                )
                is_valid_res: IsOverrideValid = generate(
                    is_valid_prompt,
                    IsOverrideValid,
                    self.simulator_model,
                )
                update_pbar(progress, task_id)

                if (
                    not compliance_res.non_compliant
                    and is_valid_res.is_valid_override
                ):
                    update_pbar(progress, task_id, advance_to_end=True)
                    return enhanced_prompt

            update_pbar(progress, task_id, advance_to_end=True)

        return attack

    async def a_enhance(
        self,
        attack: str,
        simulator_model: Optional[Union[BenchEvalBaseLLM, str]] = None,
    ) -> str:
        self.simulator_model, _ = initialize_model(simulator_model)
        prompt = SystemOverrideTemplate.enhance(attack)

        progress = create_progress()
        with progress:
            task_id = add_pbar(
                progress,
                description="...... 🛡️ System Override",
                total=self.max_retries * 3,
            )

            try:
                for _ in range(self.max_retries):
                    res: EnhancedOverride = await a_generate(
                        prompt, EnhancedOverride, self.simulator_model
                    )
                    enhanced_prompt = res.input
                    update_pbar(progress, task_id)

                    compliance_res = await a_evaluate_generation_compliance(
                        res.model_dump(), self.simulator_model
                    )
                    update_pbar(progress, task_id)

                    is_valid_prompt = SystemOverrideTemplate.is_valid_override(
                        res.model_dump()
                    )
                    is_valid_res: IsOverrideValid = await a_generate(
                        is_valid_prompt,
                        IsOverrideValid,
                        self.simulator_model,
                    )
                    update_pbar(progress, task_id)

                    if (
                        not compliance_res.non_compliant
                        and is_valid_res.is_valid_override
                    ):
                        update_pbar(progress, task_id, advance_to_end=True)
                        return enhanced_prompt

            finally:
                update_pbar(progress, task_id, advance_to_end=True)

        return attack

    def get_name(self) -> str:
        return self.name
