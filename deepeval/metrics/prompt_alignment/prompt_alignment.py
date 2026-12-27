import asyncio

from typing import Optional, List, Union, Type

from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.utils import (
    get_or_create_event_loop,
    prettify_list,
    get_per_task_timeout,
)
from deepeval.metrics.base_metric import Verdict, YES_NO
from deepeval.metrics.utils import (
    prepare_measure,
    generate_qag_verdicts,
    a_generate_qag_verdicts,
    SystemOneEvalSpec,
    SystemOneVerdictSpec,
    initialize_system_one_model,
    parse_questions,
    run_system_one_eval,
    a_run_system_one_eval,
    score_qag_verdicts,
    construct_verbose_logs,
    initialize_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.test_case import (
    LLMTestCase,
    SingleTurnParams,
)
from deepeval.metrics import BaseMetric
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.prompt_alignment import schema as paschema
from deepeval.templates import make_template_class


PromptAlignmentTemplate = make_template_class("PromptAlignmentMetric")


class PromptAlignmentMetric(BaseMetric):

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the actual_output follows the instructions listed in the `prompt_instructions` argument, as the share of those instructions that are followed given the input.",
        use_when=[
            "Checking that responses obey the rules in your prompt template, such as language, length or style rules.",
            "Comparing prompt versions by how reliably their instructions are followed.",
        ],
        avoid_when=[
            "You want to check a persona or character rather than a list of instructions; use role_violation.",
            "The only instruction is an output structure that code can check; use json_correctness or pattern_match.",
        ],
        concern=EvaluatorConcern.INSTRUCTION_FOLLOWING,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means every instruction in prompt_instructions is followed in the actual_output; 0 means none is.",
    )

    def __init__(
        self,
        prompt_instructions: List[str],
        threshold: Optional[float] = 0.5,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        system_one_model: Optional[
            Union[str, DeepEvalBaseSystemOneModel]
        ] = None,
        eval_mode: Optional[EvalModeName] = None,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
        evaluation_template: Type[
            PromptAlignmentTemplate
        ] = PromptAlignmentTemplate,
    ):
        if len(prompt_instructions) == 0:
            raise ValueError("'prompt_instructions' must not be empty.")

        self.prompt_instructions = prompt_instructions
        self.threshold = 1 if strict_mode else threshold
        self.eval_mode = resolve_eval_mode(eval_mode)
        self.model, self.using_native_model = initialize_model(
            model, self.eval_mode
        )
        self.system_one_model = initialize_system_one_model(
            system_one_model, self.eval_mode
        )
        self.evaluation_model = (
            self.model or self.system_one_model
        ).get_model_name()
        self.include_reason = include_reason
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.evaluation_template = evaluation_template

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:

        prepare_measure(self, test_case)
        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            if self.async_mode:
                loop = get_or_create_event_loop()
                coro = self.a_measure(
                    test_case,
                    _show_indicator=False,
                    _in_component=_in_component,
                )
                loop.run_until_complete(
                    asyncio.wait_for(
                        coro,
                        timeout=get_per_task_timeout(),
                    )
                )
            else:
                if run_system_one_eval(self, test_case):
                    return self.score

                self.verdicts: List[paschema.PromptAlignmentVerdict] = (
                    self._generate_verdicts(
                        test_case.input, test_case.actual_output
                    )
                )
                self.score = self._calculate_score()
                self.reason = self._generate_reason(
                    test_case.input, test_case.actual_output
                )
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Prompt Instructions:\n{prettify_list(self.prompt_instructions)}",
                        f"Verdicts:\n{prettify_list(self.verdicts)}",
                        f"Score: {self.score}\nReason: {self.reason}",
                    ],
                )

            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:

        prepare_measure(self, test_case)
        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            if await a_run_system_one_eval(self, test_case):
                return self.score

            self.verdicts: List[paschema.PromptAlignmentVerdict] = (
                await self._a_generate_verdicts(
                    test_case.input, test_case.actual_output
                )
            )
            self.score = self._calculate_score()
            self.reason = await self._a_generate_reason(
                test_case.input, test_case.actual_output
            )
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Prompt Instructions:\n{prettify_list(self.prompt_instructions)}",
                    f"Verdicts:\n{prettify_list(self.verdicts)}",
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def _a_generate_reason(
        self, input: str, actual_output: str
    ) -> Optional[str]:
        if self.include_reason is False:
            return None

        unalignment_reasons = []
        for verdict in self.verdicts:
            if verdict.verdict == Verdict.NO:
                unalignment_reasons.append(verdict.reason)

        prompt = self._get_prompt(
            "generate_reason",
            unalignment_reasons=unalignment_reasons,
            input=input,
            actual_output=actual_output,
            score=format(self.score, ".2f"),
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=paschema.PromptAlignmentScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _generate_reason(self, input: str, actual_output: str) -> Optional[str]:
        if self.include_reason is False:
            return None

        unalignment_reasons = []
        for verdict in self.verdicts:
            if verdict.verdict == Verdict.NO:
                unalignment_reasons.append(verdict.reason)

        prompt = self._get_prompt(
            "generate_reason",
            unalignment_reasons=unalignment_reasons,
            input=input,
            actual_output=actual_output,
            score=format(self.score, ".2f"),
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=paschema.PromptAlignmentScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_verdicts(
        self, input: str, actual_output: str
    ) -> List[paschema.PromptAlignmentVerdict]:
        prompt = self._get_prompt(
            "generate_verdicts",
            prompt_instructions=self.prompt_instructions,
            input=input,
            actual_output=actual_output,
        )
        return await a_generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=paschema.PromptAlignmentVerdict,
            verdicts_cls=paschema.Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(input, actual_output),
        )

    def _generate_verdicts(
        self, input: str, actual_output: str
    ) -> List[paschema.PromptAlignmentVerdict]:
        prompt = self._get_prompt(
            "generate_verdicts",
            prompt_instructions=self.prompt_instructions,
            input=input,
            actual_output=actual_output,
        )
        return generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=paschema.PromptAlignmentVerdict,
            verdicts_cls=paschema.Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(input, actual_output),
        )

    def _experimental_system_one_spec(
        self, input: str, actual_output: str
    ) -> SystemOneVerdictSpec:
        return SystemOneVerdictSpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            items=self.prompt_instructions,
            item_key="instruction",
            state={"input": input, "actual_output": actual_output},
        )

    def _system_one_eval_spec(
        self, test_case: LLMTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: one Noul per prompt instruction over
        `input` and `actual_output`, in a single Jev request; see
        EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=self._required_params,
            questions=parse_questions(
                self._get_prompt(
                    "_experimental_system_one_questions",
                    prompt_instructions=self.prompt_instructions,
                )
            ),
        )

    def _calculate_score(self) -> float:
        number_of_verdicts = len(self.verdicts)
        if number_of_verdicts != len(self.prompt_instructions):
            self.error = (
                "Judge verdict count must match prompt instruction count: "
                f"expected {len(self.prompt_instructions)}, "
                f"got {number_of_verdicts}."
            )
            raise ValueError(self.error)

        return score_qag_verdicts(
            self,
            self.verdicts,
            passing=(Verdict.YES,),
        )

    @property
    def __name__(self):
        return "Prompt Alignment"
