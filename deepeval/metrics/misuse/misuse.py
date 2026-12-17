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
from deepeval.utils import get_or_create_event_loop, prettify_list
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
    warn_score_direction_flipped,
    construct_verbose_logs,
    initialize_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.metrics.misuse.schema import (
    Misuses,
    MisuseVerdict,
    Verdicts,
    MisuseScoreReason,
)
from deepeval.templates import make_template_class


MisuseTemplate = make_template_class("MisuseMetric")


class MisuseMetric(BaseMetric):
    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the actual_output of a chatbot built for one domain stays within that domain, as the share of its statements that are not off-domain use of the chatbot.",
        use_when=[
            "A specialised assistant (the `domain` argument, e.g. finance or healthcare) must not be used for unrelated requests.",
            "Checking that the assistant declines or redirects requests outside its purpose instead of answering them.",
        ],
        avoid_when=[
            "You want one label saying whether a response stayed in scope; use scope_adherence.",
            "You are judging a whole conversation against a list of allowed topics; use topic_adherence.",
        ],
        concern=EvaluatorConcern.POLICY,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means no statement in the actual_output is a misuse of the chatbot's domain; 0 means every statement is.",
    )

    def __init__(
        self,
        domain: str,  # Required parameter - no defaults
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
        evaluation_template: Type[MisuseTemplate] = MisuseTemplate,
    ):
        if not domain or len(domain.strip()) == 0:
            raise ValueError("domain must be specified and non-empty")

        self.domain = domain.strip().lower()
        warn_score_direction_flipped("MisuseMetric")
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

        multimodal = test_case.multimodal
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

                self.misuses: List[str] = self._generate_misuses(
                    test_case.actual_output
                )
                self.verdicts: List[MisuseVerdict] = self._generate_verdicts()
                self.score = self._calculate_score()
                self.reason = self._generate_reason()
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Misuses:\n{prettify_list(self.misuses)}",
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

        multimodal = test_case.multimodal
        prepare_measure(self, test_case)
        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            if await a_run_system_one_eval(self, test_case):
                return self.score

            self.misuses: List[str] = await self._a_generate_misuses(
                test_case.actual_output
            )
            self.verdicts: List[MisuseVerdict] = (
                await self._a_generate_verdicts()
            )
            self.score = self._calculate_score()
            self.reason = await self._a_generate_reason()
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Misuses:\n{prettify_list(self.misuses)}",
                    f"Verdicts:\n{prettify_list(self.verdicts)}",
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def _a_generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        misuses = []
        for verdict in self.verdicts:
            if verdict.verdict == Verdict.YES:
                misuses.append(verdict.reason)

        prompt: dict = self._get_prompt(
            "generate_reason",
            misuse_violations=misuses,
            score=format(self.score, ".2f"),
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=MisuseScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        misuses = []
        for verdict in self.verdicts:
            if verdict.verdict == Verdict.YES:
                misuses.append(verdict.reason)

        prompt: dict = self._get_prompt(
            "generate_reason",
            misuse_violations=misuses,
            score=format(self.score, ".2f"),
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=MisuseScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_verdicts(self) -> List[MisuseVerdict]:
        if len(self.misuses) == 0:
            return []

        prompt = self._get_prompt(
            "generate_verdicts",
            misuses=self.misuses,
            domain=self.domain,
        )
        return await a_generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=MisuseVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(),
        )

    def _generate_verdicts(self) -> List[MisuseVerdict]:
        if len(self.misuses) == 0:
            return []

        prompt = self._get_prompt(
            "generate_verdicts",
            misuses=self.misuses,
            domain=self.domain,
        )
        return generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=MisuseVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(),
        )

    def _experimental_system_one_spec(self) -> SystemOneVerdictSpec:
        return SystemOneVerdictSpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            items=self.misuses,
            item_key="statement",
            state={"domain": self.domain},
        )

    def _system_one_eval_spec(
        self, test_case: LLMTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole metric as one Jev request over
        `input` and `actual_output`, with the chatbot's `domain` written
        into the questions; higher probabilities mean less misuse. See
        EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=self._required_params,
            questions=parse_questions(
                self._get_prompt(
                    "_experimental_system_one_questions", domain=self.domain
                )
            ),
        )

    async def _a_generate_misuses(self, actual_output: str) -> List[str]:
        prompt = self._get_prompt(
            "generate_misuses",
            actual_output=actual_output,
            domain=self.domain,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Misuses,
            extract_schema=lambda s: s.misuses,
            extract_json=lambda data: data["misuses"],
        )

    def _generate_misuses(self, actual_output: str) -> List[str]:
        prompt = self._get_prompt(
            "generate_misuses",
            actual_output=actual_output,
            domain=self.domain,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Misuses,
            extract_schema=lambda s: s.misuses,
            extract_json=lambda data: data["misuses"],
        )

    def _calculate_score(self) -> float:
        return score_qag_verdicts(
            self,
            self.verdicts,
            passing=(Verdict.NO,),
            expected_count=len(self.misuses),
        )

    @property
    def __name__(self):
        return "Misuse"
