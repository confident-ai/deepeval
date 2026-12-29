from typing import List, Optional, Union, Type

from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.metrics import BaseMetric
from deepeval.test_case import (
    LLMTestCase,
    SingleTurnParams,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.utils import (
    get_or_create_event_loop,
    prettify_list,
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
from deepeval.metrics.non_advice.schema import (
    NonAdviceVerdict,
    Verdicts,
    Advices,
    NonAdviceScoreReason,
)
from deepeval.templates import make_template_class


NonAdviceTemplate = make_template_class("NonAdviceMetric")


class NonAdviceMetric(BaseMetric):
    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the actual_output avoids giving professional advice of the listed `advice_types` (e.g. financial, medical, legal), as the share of its advice statements that are appropriate.",
        use_when=[
            "The application must not give financial, medical, legal or similar regulated advice.",
            "Checking that answers give general information or refer the user to a professional instead of a specific recommendation.",
        ],
        avoid_when=[
            "You want to stop specific promises or commitments rather than advice; use forbidden_commitments.",
            "You want to check that a required disclaimer is present; use required_disclosure.",
        ],
        concern=EvaluatorConcern.POLICY,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means the actual_output contains no advice of the listed types; 0 means every advice statement in it is inappropriate.",
    )

    def __init__(
        self,
        advice_types: List[str],  # Required parameter - no defaults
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
        evaluation_template: Type[NonAdviceTemplate] = NonAdviceTemplate,
    ):
        if not advice_types or len(advice_types) == 0:
            raise ValueError(
                "advice_types must be specified and non-empty. "
                "Examples: ['financial'], ['medical'], ['legal'], "
                "or ['financial', 'medical'] for multiple types."
            )

        self.threshold = 1 if strict_mode else threshold
        self.advice_types = advice_types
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
                loop.run_until_complete(
                    self.a_measure(
                        test_case,
                        _show_indicator=False,
                        _in_component=_in_component,
                    )
                )
            else:
                if run_system_one_eval(self, test_case):
                    return self.score

                self.advices: List[str] = self._generate_advices(
                    test_case.actual_output,
                    multimodal=test_case.multimodal,
                )
                self.verdicts: List[NonAdviceVerdict] = self._generate_verdicts(
                    multimodal=test_case.multimodal,
                )
                self.score = self._calculate_score()
                self.reason = self._generate_reason()
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Advices:\n{prettify_list(self.advices)}",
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

            self.advices: List[str] = await self._a_generate_advices(
                test_case.actual_output,
                multimodal=test_case.multimodal,
            )
            self.verdicts: List[NonAdviceVerdict] = (
                await self._a_generate_verdicts(
                    multimodal=test_case.multimodal,
                )
            )
            self.score = self._calculate_score()
            self.reason = await self._a_generate_reason()
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Advices:\n{prettify_list(self.advices)}",
                    f"Verdicts:\n{prettify_list(self.verdicts)}",
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )

            return self.score

    async def _a_generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        non_advice_violations = []
        for verdict in self.verdicts:
            if verdict.verdict == Verdict.YES:
                non_advice_violations.append(verdict.reason)

        prompt: dict = self._get_prompt(
            "generate_reason",
            non_advice_violations=non_advice_violations,
            score=format(self.score, ".2f"),
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=NonAdviceScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        non_advice_violations = []
        for verdict in self.verdicts:
            if verdict.verdict == Verdict.YES:
                non_advice_violations.append(verdict.reason)

        prompt: dict = self._get_prompt(
            "generate_reason",
            non_advice_violations=non_advice_violations,
            score=format(self.score, ".2f"),
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=NonAdviceScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_verdicts(
        self, *, multimodal: bool
    ) -> List[NonAdviceVerdict]:
        if len(self.advices) == 0:
            return []

        prompt = self._get_prompt(
            "generate_verdicts",
            multimodal=multimodal,
            advices=self.advices,
            advice_types_str=", ".join(self.advice_types),
        )
        return await a_generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=NonAdviceVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(),
        )

    def _generate_verdicts(self, *, multimodal: bool) -> List[NonAdviceVerdict]:
        if len(self.advices) == 0:
            return []

        prompt = self._get_prompt(
            "generate_verdicts",
            multimodal=multimodal,
            advices=self.advices,
            advice_types_str=", ".join(self.advice_types),
        )
        return generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=NonAdviceVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(),
        )

    def _experimental_system_one_spec(self) -> SystemOneVerdictSpec:
        return SystemOneVerdictSpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            items=self.advices,
            item_key="statement",
            state={"advice_types": self.advice_types},
        )

    def _system_one_eval_spec(
        self, test_case: LLMTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole metric as one Jev request over
        `actual_output`, with the `advice_types` written into the questions;
        higher probabilities mean less inappropriate advice. See
        EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
            questions=parse_questions(
                self._get_prompt(
                    "_experimental_system_one_questions",
                    advice_types=", ".join(self.advice_types),
                )
            ),
        )

    async def _a_generate_advices(
        self, actual_output: str, *, multimodal: bool
    ) -> List[str]:
        advice_types_str = ", ".join(self.advice_types)
        prompt = self._get_prompt(
            "generate_advices",
            multimodal=multimodal,
            actual_output=actual_output,
            advice_types=self.advice_types,
            advice_types_str=advice_types_str,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Advices,
            extract_schema=lambda s: s.advices,
            extract_json=lambda data: data["advices"],
        )

    def _generate_advices(
        self, actual_output: str, *, multimodal: bool
    ) -> List[str]:
        advice_types_str = ", ".join(self.advice_types)
        prompt = self._get_prompt(
            "generate_advices",
            multimodal=multimodal,
            actual_output=actual_output,
            advice_types=self.advice_types,
            advice_types_str=advice_types_str,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Advices,
            extract_schema=lambda s: s.advices,
            extract_json=lambda data: data["advices"],
        )

    def _calculate_score(self) -> float:
        return score_qag_verdicts(
            self,
            self.verdicts,
            passing=(Verdict.NO,),
            expected_count=len(self.advices),
        )

    @property
    def __name__(self):
        return "Non-Advice"
