"""Agent-as-a-judge: an AI agent with tools judges a test case against
criteria you write."""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from deepeval.config.settings import get_settings
from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import BaseMetric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
    initialize_model,
)
from deepeval.metrics.utils.generation import accrue_token_usage
from deepeval.models import DeepEvalBaseLLM
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.utils import get_or_create_event_loop, prettify_list

# One entry per judge model call, as the model returned it. Native models
# return an `EvaluationCost`, which also carries that call's token counts.
Costs = List[Optional[float]]


@dataclass
class JudgeTool:
    """A tool the judge agent can call while it investigates."""

    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema of the tool's arguments
    fn: Callable[..., Any]


@dataclass
class AgentJudgeRun:
    """What one run of the judge agent produced."""

    verdict: Any = None  # the agent's final verdict, read by `_calculate_score`
    steps: List[str] = field(default_factory=list)  # for verbose logs
    costs: Costs = field(default_factory=list)


class AgentJudge(BaseMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures how well a test case meets criteria you write, by having an AI agent investigate the test case fields listed in evaluation_params (or the trace when none are listed) with tools, over several steps, before it gives a verdict.",
        use_when=[
            "Checking the criteria takes investigation a single read cannot do, such as following a long trace step by step or cross-checking several fields against each other.",
            "You are judging an AI agent's run end to end against your own criteria and want the judge to dig into the trace rather than read it in one pass.",
        ],
        avoid_when=[
            "One LLM judgment over the test case or trace is enough; use g_eval, which is cheaper and faster.",
            "A built-in evaluator already covers what you want to check, such as task_completion or tool_correctness.",
        ],
        concern=EvaluatorConcern.GENERAL_PURPOSE,
        targets=[EvaluatorTarget.SINGLE_TURN, EvaluatorTarget.TRAJECTORY],
        eval_modes=[EvaluatorEvalMode.LLM],
        score_meaning="1 means the judge agent found the test case fully meets your criteria; 0 means it does not meet them at all.",
    )

    def __init__(
        self,
        name: str,
        criteria: str,
        evaluation_params: Optional[List[SingleTurnParams]] = None,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        threshold: float = 0.5,
        max_steps: int = 10,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        if evaluation_params is not None and len(evaluation_params) == 0:
            raise ValueError("evaluation_params cannot be an empty list.")
        if not criteria or not criteria.strip():
            raise ValueError("criteria cannot be empty.")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.name = name
        self.criteria = criteria
        self.evaluation_params = evaluation_params
        self.model, self.using_native_model = initialize_model(model)
        self.evaluation_model = self.model.get_model_name()
        self.threshold = 1 if strict_mode else threshold
        self.max_steps = max_steps
        self.include_reason = include_reason
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        self._validate(test_case)
        self._reset_usage()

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
                settings = get_settings()
                loop.run_until_complete(
                    asyncio.wait_for(
                        coro,
                        timeout=(
                            None
                            if settings.DEEPEVAL_DISABLE_TIMEOUTS
                            else settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS
                        ),
                    )
                )
            else:
                tools = self._build_tools(test_case)
                run = self._run_agent(test_case, tools)
                self._accrue_usage(run.costs)
                self.score = self._final_score(run)
                if self.include_reason:
                    self.reason, costs = self._generate_reason(run)
                    self._accrue_usage(costs)
                else:
                    self.reason = None
                self.success = self.is_successful()
                self.verbose_logs = self._verbose_logs(tools, run)

            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        self._validate(test_case)
        self._reset_usage()

        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            tools = self._build_tools(test_case)
            run = await self._a_run_agent(test_case, tools)
            self._accrue_usage(run.costs)
            self.score = self._final_score(run)
            if self.include_reason:
                self.reason, costs = await self._a_generate_reason(run)
                self._accrue_usage(costs)
            else:
                self.reason = None
            self.success = self.is_successful()
            self.verbose_logs = self._verbose_logs(tools, run)

            return self.score

    @property
    def requires_trace(self) -> bool:
        return not self.evaluation_params

    ##############################################
    # Judging (not implemented yet)
    ##############################################

    def _build_tools(self, test_case: LLMTestCase) -> List[JudgeTool]:
        """Build the tools the judge agent can call to inspect what it is
        judging: the fields in `evaluation_params`, or `test_case._trace_dict`
        when there are none. Makes no model calls. Returns the tools."""
        raise NotImplementedError

    def _run_agent(
        self, test_case: LLMTestCase, tools: List[JudgeTool]
    ) -> AgentJudgeRun:
        """Run the judge agent loop against `self.criteria`: each step the
        model either calls one of `tools` or gives its final verdict, for at
        most `self.max_steps` steps. Returns the verdict, a log line per step,
        and the cost of every model call (empty for non-native models)."""
        raise NotImplementedError

    async def _a_run_agent(
        self, test_case: LLMTestCase, tools: List[JudgeTool]
    ) -> AgentJudgeRun:
        """Async `_run_agent`."""
        raise NotImplementedError

    def _calculate_score(self, run: AgentJudgeRun) -> float:
        """Turn `run.verdict` into a score from 0 to 1. Makes no model
        calls. Returns the score."""
        raise NotImplementedError

    def _generate_reason(self, run: AgentJudgeRun) -> Tuple[str, Costs]:
        """Explain the score from the agent's verdict and steps. Returns the
        reason and the cost of every model call it made (empty if none)."""
        raise NotImplementedError

    async def _a_generate_reason(self, run: AgentJudgeRun) -> Tuple[str, Costs]:
        """Async `_generate_reason`."""
        raise NotImplementedError

    ##############################################
    # Lifecycle
    ##############################################

    def _validate(self, test_case: LLMTestCase) -> None:
        multimodal = test_case.multimodal
        if not self.requires_trace:
            check_llm_test_case_params(
                test_case,
                self.evaluation_params,
                None,
                None,
                self,
                self.model,
                multimodal,
            )
            return

        if not isinstance(test_case, LLMTestCase):
            check_llm_test_case_params(
                test_case, [], None, None, self, self.model, multimodal
            )
        if not isinstance(test_case._trace_dict, Dict):
            error_str = (
                f"The '{self.__name__}' metric has no evaluation_params, so it "
                "evaluates the trace, but this test case has none. Run it on a "
                "traced component (`@observe` or `evals_iterator`), or pass "
                "evaluation_params to evaluate a plain LLMTestCase."
            )
            self.error = error_str
            raise MissingTestCaseParamsError(error_str)

    def _reset_usage(self) -> None:
        native = self.using_native_model
        self.evaluation_cost = 0 if native else None
        self.input_tokens = 0 if native else None
        self.output_tokens = 0 if native else None

    def _accrue_usage(self, costs: Costs) -> None:
        for cost in costs:
            self._accrue_cost(cost)
            accrue_token_usage(self, cost)

    def _final_score(self, run: AgentJudgeRun) -> float:
        score = self._calculate_score(run)
        return 0 if self.strict_mode and score < self.threshold else score

    def _verbose_logs(self, tools: List[JudgeTool], run: AgentJudgeRun) -> str:
        judged = (
            "Trace"
            if self.requires_trace
            else prettify_list([p.value for p in self.evaluation_params])
        )
        return construct_verbose_logs(
            self,
            steps=[
                f"Criteria:\n{self.criteria}",
                f"Judging:\n{judged}",
                f"Tools:\n{prettify_list([t.name for t in tools])}",
                f"Agent Steps:\n{prettify_list(run.steps)}",
                f"Score: {self.score}\nReason: {self.reason}",
            ],
        )

    @property
    def __name__(self):
        return f"{self.name} [Agent Judge]"
