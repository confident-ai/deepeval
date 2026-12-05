import asyncio
import itertools
from typing import Optional, Union, Dict, List, Type

from deepeval.metrics import BaseConversationalMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.metrics.base_metric import Verdict, YES_NO
from deepeval.metrics.utils import (
    prepare_measure,
    generate_qag_verdict,
    a_generate_qag_verdict,
    score_qag_verdicts,
    construct_verbose_logs,
    get_turns_in_sliding_window,
    get_unit_interactions,
    initialize_model,
    initialize_system_one_model,
    convert_turn_to_dict,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
    SystemOneBinarySpec,
    SystemOneEvalSpec,
    parse_questions,
    run_system_one_eval,
    a_run_system_one_eval,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.test_case import ConversationalTestCase, Turn, MultiTurnParams
from deepeval.utils import get_or_create_event_loop, prettify_list
from deepeval.metrics.turn_relevancy.schema import (
    TurnRelevancyVerdict,
    TurnRelevancyScoreReason,
)
from deepeval.templates import make_template_class


TurnRelevancyTemplate = make_template_class("TurnRelevancyMetric")


class TurnRelevancyMetric(BaseConversationalMetric):
    _required_test_case_params = [MultiTurnParams.CONTENT, MultiTurnParams.ROLE]
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of assistant turns in `turns` that are relevant to the conversation turns that came before them.",
        use_when=[
            "You want to find the points in a conversation where a chatbot gave an off-target reply.",
            "You are judging replies turn by turn rather than the outcome of the whole conversation.",
        ],
        avoid_when=[
            "You are evaluating a single input and output; use answer_relevancy.",
            "You want to know whether the user's requests were met by the end; use conversation_completeness.",
        ],
        concern=EvaluatorConcern.RELEVANCE,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means every assistant turn was relevant to the preceding turns; 0 means none were.",
    )

    def __init__(
        self,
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
        window_size: int = 10,
        template_class: Optional[str] = None,
        flaky: bool = False,
        evaluation_template: Type[
            TurnRelevancyTemplate
        ] = TurnRelevancyTemplate,
    ):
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
        self.window_size = window_size
        self.template_class = template_class
        self.evaluation_template = evaluation_template

    def measure(
        self,
        test_case: ConversationalTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ):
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

                unit_interactions = get_unit_interactions(test_case.turns)
                turns_windows: List[List[Turn]] = [
                    list(itertools.chain(*window))
                    for window in get_turns_in_sliding_window(
                        unit_interactions, self.window_size
                    )
                ]

                self.verdicts = [
                    self._generate_verdict(window, test_case.multimodal)
                    for window in turns_windows
                ]
                self._expected_count = len(turns_windows)

                self.score = self._calculate_score()
                self.reason = self._generate_reason()
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Turns Sliding Windows (size={self.window_size}):\n{prettify_list(turns_windows)}",
                        f"Verdicts:\n{prettify_list(self.verdicts)}",
                        f"Score: {self.score}\nReason: {self.reason}",
                    ],
                )
            return self.score

    async def a_measure(
        self,
        test_case: ConversationalTestCase,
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

            unit_interactions = get_unit_interactions(test_case.turns)
            turns_windows: List[List[Turn]] = [
                list(itertools.chain(*window))
                for window in get_turns_in_sliding_window(
                    unit_interactions, self.window_size
                )
            ]

            self.verdicts = await asyncio.gather(
                *[
                    self._a_generate_verdict(window, test_case.multimodal)
                    for window in turns_windows
                ]
            )
            self._expected_count = len(turns_windows)

            self.score = self._calculate_score()
            self.reason = await self._a_generate_reason()
            self.success = self.is_successful()

            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Turns Sliding Windows (size={self.window_size}):\n{prettify_list(turns_windows)}",
                    f"Verdicts:\n{prettify_list(self.verdicts)}",
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def _a_generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        irrelevancies: List[Dict[str, str]] = []
        for index, verdict in enumerate(self.verdicts):
            if (
                verdict is not None
                and verdict.verdict is not None
                and verdict.verdict == Verdict.NO
            ):
                irrelevancies.append(
                    {"message number": f"{index+1}", "reason": verdict.reason}
                )

        prompt = self._get_prompt(
            "generate_reason",
            score=self.score,
            irrelevancies=irrelevancies,
            template_class=self.template_class,
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=TurnRelevancyScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        irrelevancies: List[Dict[str, str]] = []
        for index, verdict in enumerate(self.verdicts):
            if (
                verdict is not None
                and verdict.verdict is not None
                and verdict.verdict == Verdict.NO
            ):
                irrelevancies.append(
                    {"message number": f"{index+1}", "reason": verdict.reason}
                )

        prompt = self._get_prompt(
            "generate_reason",
            score=self.score,
            irrelevancies=irrelevancies,
            template_class=self.template_class,
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=TurnRelevancyScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_verdict(
        self, turns_sliding_window: List[Turn], multimodal: bool
    ) -> TurnRelevancyVerdict:
        sliding_window = [
            convert_turn_to_dict(turn) for turn in turns_sliding_window
        ]
        prompt = self._get_prompt(
            "generate_verdicts",
            sliding_window=sliding_window,
            template_class=self.template_class,
        )

        return await a_generate_qag_verdict(
            metric=self,
            prompt=prompt,
            verdict_cls=TurnRelevancyVerdict,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(
                sliding_window, multimodal
            ),
        )

    def _generate_verdict(
        self, turns_sliding_window: List[Turn], multimodal: bool
    ) -> TurnRelevancyVerdict:
        sliding_window = [
            convert_turn_to_dict(turn) for turn in turns_sliding_window
        ]
        prompt = self._get_prompt(
            "generate_verdicts",
            sliding_window=sliding_window,
            template_class=self.template_class,
        )

        return generate_qag_verdict(
            metric=self,
            prompt=prompt,
            verdict_cls=TurnRelevancyVerdict,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(
                sliding_window, multimodal
            ),
        )

    def _experimental_system_one_spec(
        self, sliding_window: List[Dict], multimodal: bool
    ) -> Optional[SystemOneBinarySpec]:
        if multimodal:
            return None
        return SystemOneBinarySpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            state={"turns": sliding_window},
        )

    def _system_one_eval_spec(
        self, test_case: ConversationalTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole conversation as one Jev request,
        each turn carrying its `role` and `content`; see EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=self._required_test_case_params,
            questions=parse_questions(
                self._get_prompt("_experimental_system_one_questions")
            ),
        )

    def _calculate_score(self) -> float:
        # None verdicts (failed generation / out-of-vocabulary replies) are
        # dropped by score_qag_verdicts.
        return score_qag_verdicts(
            self,
            self.verdicts,
            passing=(Verdict.YES,),
            expected_count=getattr(self, "_expected_count", None),
        )

    @property
    def __name__(self):
        return "Turn Relevancy"
