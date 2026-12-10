"""JevEval: a score metric whose decision points are answered by TypeSafe AI's
System One model (Jev) with calibrated probabilities, never generated text.

The user defines the decision points as ``Noul`` / ``Score`` / ``Choice``
questions. DeepEval sends them to Jev in one ``decide()`` call, maps each
answer onto ``[0, 1]`` and takes a weighted mean. No LLM is involved at any
point: the reason is deterministic text built from Jev's answers and their
confidence.

Without ``evaluation_params`` the state is the agent's trace instead of test
case fields, so the questions can ask about the whole trajectory.
"""

import asyncio
from typing import Any, Dict, List, Optional, Sequence, Union

from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import BaseMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    accrue_token_usage,
    check_llm_test_case_params,
    compact_trace,
    construct_verbose_logs,
    format_system_one_reason,
)
from deepeval.models import DeepEvalBaseSystemOneModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.utils import get_or_create_event_loop
from deepeval.config.settings import get_settings

from .questions import JevQuestion, QuestionOutcome
from .utils import (
    aggregate,
    aggregate_strict,
    build_questions,
    construct_single_turn_state,
    format_outcomes_for_logs,
    initialize_jev_model,
    mark_strict,
    min_confidence,
    outcomes_from_answers,
    validate_questions,
)


class JevEval(BaseMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures a test case as the weighted mean of the answers a decision model gives to yes/no, score and choice questions you write about the fields listed in evaluation_params (or about the trace when none are listed).",
        use_when=[
            "You already know the exact questions you want decided and can write each one as a yes/no, score or choice question.",
            "You want the same test case to get the same score and reason on every run, with no LLM judge involved.",
        ],
        avoid_when=[
            "You only have one-line criteria and want an LLM judge to work out the evaluation steps; use g_eval.",
            "You are judging a whole conversation; use conversational_jev_eval.",
        ],
        concern=EvaluatorConcern.GENERAL_PURPOSE,
        targets=[EvaluatorTarget.SINGLE_TURN, EvaluatorTarget.TRAJECTORY],
        eval_modes=[EvaluatorEvalMode.SYSTEM_ONE],
        score_meaning="1 means every applicable question got its best possible answer; 0 means every one got its worst. In between it is the weighted mean of the answers.",
    )

    def __init__(
        self,
        name: str,
        evaluation_params: Optional[List[SingleTurnParams]] = None,
        questions: Optional[Sequence[JevQuestion]] = None,
        system_one_model: Optional[
            Union[str, DeepEvalBaseSystemOneModel]
        ] = None,
        include_reason: bool = True,
        threshold: Optional[float] = 0.5,
        strict_mode: bool = False,
        async_mode: bool = True,
        verbose_mode: bool = False,
        flaky: bool = False,
        _include_jev_eval_suffix: bool = True,
    ):
        if evaluation_params is not None and len(evaluation_params) == 0:
            raise ValueError(
                "evaluation_params cannot be an empty list; list the test case "
                "fields your questions refer to, or omit it to evaluate the "
                "trace."
            )
        self.name = name
        self.evaluation_params = (
            list(evaluation_params) if evaluation_params is not None else None
        )
        self.questions = validate_questions(questions)
        self.system_one_model = initialize_jev_model(system_one_model)
        self.include_reason = include_reason
        self.evaluation_model = self.system_one_model.get_model_name()
        self.strict_mode = strict_mode
        self.threshold = 1 if strict_mode else threshold
        self.async_mode = async_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self._include_jev_eval_suffix = _include_jev_eval_suffix
        self.score_breakdown: Optional[List[Dict[str, Any]]] = None
        self.confidence: Optional[float] = None

    ###############################################
    # Measure
    ###############################################

    @property
    def requires_trace(self) -> bool:
        return not self.evaluation_params

    def _check_params(self, test_case: LLMTestCase) -> None:
        if (
            test_case.multimodal
            and not self.system_one_model.supports_multimodal()
        ):
            raise ValueError(
                f"{self.__name__} evaluates text only: Jev has no image "
                "input. Pass a text-only LLMTestCase."
            )
        check_llm_test_case_params(
            test_case,
            self.evaluation_params or [],
            None,
            None,
            self,
            None,
            False,
        )
        if self.requires_trace and not isinstance(test_case._trace_dict, Dict):
            error_str = (
                f"The '{self.__name__}' metric has no evaluation_params, so it "
                "evaluates the trace, but this test case has none. Run it on a "
                "traced component (`@observe` or `evals_iterator`), or pass "
                "evaluation_params to evaluate a plain LLMTestCase."
            )
            self.error = error_str
            raise MissingTestCaseParamsError(error_str)

    def _state(self, test_case: LLMTestCase) -> Dict[str, Any]:
        if self.requires_trace:
            return {"trace": compact_trace(test_case._trace_dict)}
        return construct_single_turn_state(self.evaluation_params, test_case)

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        self._check_params(test_case)
        self._reset_cost()

        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            if self.async_mode:
                loop = get_or_create_event_loop()
                settings = get_settings()
                loop.run_until_complete(
                    asyncio.wait_for(
                        self.a_measure(
                            test_case,
                            _show_indicator=False,
                            _in_component=_in_component,
                        ),
                        timeout=(
                            None
                            if settings.DEEPEVAL_DISABLE_TIMEOUTS
                            else settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS
                        ),
                    )
                )
            else:
                outcomes = self._decide(self._state(test_case))
                self._finalize(outcomes)
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        self._check_params(test_case)
        self._reset_cost()

        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            outcomes = await self._a_decide(self._state(test_case))
            self._finalize(outcomes)
            return self.score

    ###############################################
    # Decision (Jev)
    ###############################################

    def _decide(self, state: Dict[str, Any]) -> List[QuestionOutcome]:
        answers, cost = self.system_one_model.decide(
            state, build_questions(self.questions)
        )
        self._accrue(cost)
        return outcomes_from_answers(self.questions, answers)

    async def _a_decide(self, state: Dict[str, Any]) -> List[QuestionOutcome]:
        answers, cost = await self.system_one_model.a_decide(
            state, build_questions(self.questions)
        )
        self._accrue(cost)
        return outcomes_from_answers(self.questions, answers)

    ###############################################
    # Reason (deterministic, no model call)
    ###############################################

    def _generate_reason(self, outcomes: List[QuestionOutcome]) -> str:
        if self.include_reason is False:
            return None
        return format_system_one_reason(self, outcomes)

    ###############################################
    # Bookkeeping
    ###############################################

    def _reset_cost(self) -> None:
        self.evaluation_cost = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def _accrue(self, cost: Any) -> None:
        self._accrue_cost(cost)
        accrue_token_usage(self, cost)

    def _finalize(self, outcomes: List[QuestionOutcome]) -> None:
        if self.strict_mode:
            outcomes = mark_strict(self.questions, outcomes)
            self.score = aggregate_strict(outcomes)
        else:
            self.score = aggregate(outcomes)
        self._system_one_outcomes = outcomes
        self.score_breakdown = [o.model_dump() for o in outcomes]
        self.confidence = min_confidence(outcomes)
        self.reason = self._generate_reason(outcomes)
        self.success = self.is_successful()
        self.verbose_logs = construct_verbose_logs(
            self,
            steps=[
                f"Questions:\n{format_outcomes_for_logs(outcomes)}",
                f"Score: {self.score}\nConfidence: {self.confidence}",
                f"Reason: {self.reason}",
            ],
        )

    @property
    def __name__(self):
        if self._include_jev_eval_suffix:
            return f"{self.name} [JevEval]"
        return self.name
