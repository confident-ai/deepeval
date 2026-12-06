from typing import Dict, Optional, List, Union, Type

from bencheval.utils import get_or_create_event_loop, serialize_to_json
from bencheval.metrics.utils import (
    prepare_measure,
    construct_verbose_logs,
    initialize_model,
    initialize_system_one_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
    SystemOneEvalSpec,
    SystemOneScoreSpec,
    compact_trace,
    format_decision_reason,
    parse_questions,
    run_system_one_eval,
    a_run_system_one_eval,
    system_one_score,
    a_system_one_score,
)
from bencheval.config.eval_mode import EvalModeName, resolve_eval_mode
from bencheval.test_case import LLMTestCase, SingleTurnParams
from bencheval.metrics import BaseMetric
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from bencheval.models import BenchEvalBaseLLM, BenchEvalBaseSystemOneModel
from bencheval.metrics.indicator import metric_progress_indicator
from bencheval.metrics.step_efficiency.schema import Task, EfficiencyVerdict
from bencheval.templates import make_template_class


StepEfficiencyTemplate = make_template_class("StepEfficiencyMetric")

STEP_EFFICIENCY_LEVELS = [
    "Highly inefficient",
    "Low efficiency",
    "Moderate efficiency",
    "Strong efficiency",
    "Perfectly efficient",
]


class StepEfficiencyMetric(BaseMetric):

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    requires_trace = True
    evaluator_info = EvaluatorInfo(
        summary="Measures how efficiently an AI agent completed its task, penalizing steps in its trace that were not needed.",
        use_when=[
            "Finding AI agents that loop, repeat tool calls or take detours.",
            "Keeping the cost and latency of multi-step agent runs down.",
        ],
        avoid_when=[
            "You want to know whether the task was completed at all; use task_completion.",
        ],
        systems=[EvaluatorSystem.AI_AGENT],
        concern=EvaluatorConcern.EFFICIENCY,
        targets=[EvaluatorTarget.TRAJECTORY],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means every step was needed to finish the task; lower scores mean more unnecessary steps.",
    )

    def __init__(
        self,
        threshold: Optional[float] = 0.5,
        model: Optional[Union[str, BenchEvalBaseLLM]] = None,
        system_one_model: Optional[
            Union[str, BenchEvalBaseSystemOneModel]
        ] = None,
        eval_mode: Optional[EvalModeName] = None,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
        evaluation_template: Type[
            StepEfficiencyTemplate
        ] = StepEfficiencyTemplate,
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
        self.requires_trace = True
        self.evaluation_template = evaluation_template

    def measure(
        self,
        test_case: LLMTestCase,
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

                task = self._extract_task_from_trace(test_case)
                efficiency_verdict = self._get_score(task, test_case)
                self.score = (
                    0
                    if self.strict_mode
                    and efficiency_verdict.score < self.threshold
                    else efficiency_verdict.score
                )
                self.reason = efficiency_verdict.reason
                if not self.include_reason:
                    self.reason = None
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Task: {task} \n",
                        f"Efficiency Score: {self.score}",
                        f"Efficiency Reason: {self.reason}",
                    ],
                )

                return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ):
        prepare_measure(self, test_case)

        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            if await a_run_system_one_eval(self, test_case):
                return self.score

            task = await self._a_extract_task_from_trace(test_case)
            efficiency_verdict = await self._a_get_score(task, test_case)
            self.score = (
                0
                if self.strict_mode
                and efficiency_verdict.score < self.threshold
                else efficiency_verdict.score
            )
            self.reason = efficiency_verdict.reason
            if not self.include_reason:
                self.reason = None
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Task: {task} \n",
                    f"Efficiency Score: {self.score}",
                    f"Efficiency Reason: {self.reason}",
                ],
            )

            return self.score

    def _get_score(
        self, task: str, test_case: LLMTestCase
    ) -> EfficiencyVerdict:
        value = system_one_score(
            self, self._system_one_score_spec(task, test_case)
        )
        if value is not None:
            return self._system_one_verdict(value)
        trace_json_str = serialize_to_json(test_case._trace_dict, indent=2)
        prompt = self._get_prompt(
            "get_execution_efficiency",
            task=task,
            trace_json_str=trace_json_str,
            multimodal=test_case.multimodal,
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=EfficiencyVerdict,
            extract_schema=lambda s: s,
            extract_json=lambda data: EfficiencyVerdict(**data),
        )

    async def _a_get_score(
        self, task: str, test_case: LLMTestCase
    ) -> EfficiencyVerdict:
        value = await a_system_one_score(
            self, self._system_one_score_spec(task, test_case)
        )
        if value is not None:
            return self._system_one_verdict(value)
        trace_json_str = serialize_to_json(test_case._trace_dict, indent=2)
        prompt = self._get_prompt(
            "get_execution_efficiency",
            task=task,
            trace_json_str=trace_json_str,
            multimodal=test_case.multimodal,
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=EfficiencyVerdict,
            extract_schema=lambda s: s,
            extract_json=lambda data: EfficiencyVerdict(**data),
        )

    def _extract_task_from_trace(self, test_case: LLMTestCase) -> str:
        trace_json = serialize_to_json(test_case._trace_dict, indent=2)
        prompt = self._get_prompt(
            "extract_task_from_trace",
            trace_json=trace_json,
            multimodal=test_case.multimodal,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Task,
            extract_schema=lambda s: s.task,
            extract_json=lambda data: data["task"],
        )

    async def _a_extract_task_from_trace(self, test_case: LLMTestCase) -> str:
        trace_json = serialize_to_json(test_case._trace_dict, indent=2)
        prompt = self._get_prompt(
            "extract_task_from_trace",
            trace_json=trace_json,
            multimodal=test_case.multimodal,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Task,
            extract_schema=lambda s: s.task,
            extract_json=lambda data: data["task"],
        )

    def _system_one_score_spec(
        self, task: str, test_case: LLMTestCase
    ) -> Optional[SystemOneScoreSpec]:
        if test_case.multimodal or not isinstance(test_case._trace_dict, Dict):
            return None
        return SystemOneScoreSpec(
            instructions=self._get_prompt("_experimental_system_one_score"),
            levels=STEP_EFFICIENCY_LEVELS,
            state={
                "task": task,
                "trace": compact_trace(test_case._trace_dict),
            },
        )

    def _system_one_verdict(self, value: float) -> EfficiencyVerdict:
        return EfficiencyVerdict(
            score=value,
            reason=format_decision_reason(self, "step efficiency", value),
        )

    def _system_one_eval_spec(
        self, test_case: LLMTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole metric as one Jev request over
        the trace (or `input`, `actual_output` and `tools_called` when there
        is none); see EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        has_trace = isinstance(test_case._trace_dict, Dict)
        return SystemOneEvalSpec(
            evaluation_params=(
                []
                if has_trace
                else [
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.TOOLS_CALLED,
                ]
            ),
            questions=parse_questions(
                self._get_prompt(
                    "_experimental_system_one_questions",
                    has_trace=has_trace,
                )
            ),
            extra_state={
                "trace": (
                    compact_trace(test_case._trace_dict) if has_trace else None
                ),
            },
        )

    @property
    def __name__(self):
        return "Step Efficiency"
