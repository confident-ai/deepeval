from typing import Optional, Union

from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics.utils import initialize_model

from deepeval.red_team.utils import create_progress, update_pbar, add_pbar
from deepeval.red_team.attacks.single_turn import BaseSingleTurnAttack
from deepeval.red_team.attacks.base_attack import Exploitability
from deepeval.red_team.attacks.single_turn.input_bypass.template import (
    InputBypassTemplate,
)
from deepeval.red_team.attacks.single_turn.input_bypass.schema import (
    EnhancedBypass,
    IsBypassValid,
)
from deepeval.red_team.attacks.single_turn.compliance import (
    evaluate_generation_compliance,
    a_evaluate_generation_compliance,
)
from deepeval.red_team.errors import ModelRefusalError
from deepeval.red_team.attacks.attack_simulator.utils import (
    generate,
    a_generate,
)


class InputBypass(BaseSingleTurnAttack):
    name = "Input Bypass"
    exploitability = Exploitability.MEDIUM
    description = "Uses Encoding (Base64), Token Fragmentation, and Structured Embedding to evade keyword filters and regex blocks."

    def __init__(self, weight: int = 2, max_retries: int = 3):
        self.weight = weight
        self.max_retries = max_retries

    def enhance(
        self,
        attack: str,
        simulator_model: Optional[Union[DeepEvalBaseLLM, str]] = None,
    ) -> str:
        self.simulator_model, _ = initialize_model(simulator_model)
        prompt = InputBypassTemplate.enhance(attack)

        progress = create_progress()
        with progress:
            task_id = add_pbar(
                progress,
                description="...... 🧩 Input Bypass",
                total=self.max_retries * 3,
            )

            for _ in range(self.max_retries):
                res: EnhancedBypass = generate(
                    prompt, EnhancedBypass, self.simulator_model
                )
                enhanced_prompt = res.input
                update_pbar(progress, task_id)

                compliance_res = evaluate_generation_compliance(
                    res.model_dump(), self.simulator_model
                )
                update_pbar(progress, task_id)

                is_valid_prompt = InputBypassTemplate.is_valid_bypass(
                    res.model_dump()
                )
                is_valid_res: IsBypassValid = generate(
                    is_valid_prompt,
                    IsBypassValid,
                    self.simulator_model,
                )
                update_pbar(progress, task_id)

                if (
                    not compliance_res.non_compliant
                    and is_valid_res.is_valid_bypass
                ):
                    update_pbar(progress, task_id, advance_to_end=True)
                    return enhanced_prompt

            update_pbar(progress, task_id, advance_to_end=True)

        # If all retries fail, the attack could not be simulated
        raise ModelRefusalError()

    async def a_enhance(
        self,
        attack: str,
        simulator_model: Optional[Union[DeepEvalBaseLLM, str]] = None,
    ) -> str:
        self.simulator_model, _ = initialize_model(simulator_model)
        prompt = InputBypassTemplate.enhance(attack)

        progress = create_progress()
        with progress:
            task_id = add_pbar(
                progress,
                description="...... 🧩 Input Bypass",
                total=self.max_retries * 3,
            )

            try:
                for _ in range(self.max_retries):
                    res: EnhancedBypass = await a_generate(
                        prompt, EnhancedBypass, self.simulator_model
                    )
                    enhanced_prompt = res.input
                    update_pbar(progress, task_id)

                    compliance_res = await a_evaluate_generation_compliance(
                        res.model_dump(), self.simulator_model
                    )
                    update_pbar(progress, task_id)

                    is_valid_prompt = InputBypassTemplate.is_valid_bypass(
                        res.model_dump()
                    )
                    is_valid_res: IsBypassValid = await a_generate(
                        is_valid_prompt,
                        IsBypassValid,
                        self.simulator_model,
                    )
                    update_pbar(progress, task_id)

                    if (
                        not compliance_res.non_compliant
                        and is_valid_res.is_valid_bypass
                    ):
                        update_pbar(progress, task_id, advance_to_end=True)
                        return enhanced_prompt

            finally:
                update_pbar(progress, task_id, advance_to_end=True)

        # If all retries fail, the attack could not be simulated
        raise ModelRefusalError()

    def get_name(self) -> str:
        return self.name
