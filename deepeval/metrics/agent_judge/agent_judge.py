"""Agent-as-a-judge: you say in plain words what you want evaluated, and an
AI agent works out how to evaluate it.

It is a higher-level way to evaluate than picking metrics yourself: the
prompt can be as short as "evaluate whether retrieval is good enough", and
the judge agent decides which parts of the test case to inspect and which
deepeval evaluators to run, using the descriptions in
``deepeval.semantic_layer.evaluator``.

One class judges every kind of test case. It looks at what it was given and
judges it accordingly: a conversation (``ConversationalTestCase``), an AI
agent's trace (an ``LLMTestCase`` with a trace attached), or a single turn
(any other ``LLMTestCase``)."""

import asyncio
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

from deepeval.config.settings import get_settings
from deepeval.config.eval_mode import EvalMode, normalize_eval_mode
from deepeval.config.voice_eval_mode import normalize_voice_eval_mode
from deepeval.errors import DeepEvalError, MissingTestCaseParamsError
from deepeval.metrics import BaseConversationalMetric, BaseMetric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_conversational_test_case_params,
    check_llm_test_case_params,
    construct_verbose_logs,
    initialize_model,
    initialize_system_one_model,
)
from deepeval.metrics.utils.generation import accrue_token_usage
from deepeval.models import (
    DeepEvalBaseAudioDecisionModel,
    DeepEvalBaseLLM,
    DeepEvalBaseSystemOneModel,
)
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorDescription,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorModel,
    EvaluatorTarget,
    describe_evaluator,
    list_evaluators,
    required_models,
)
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MultiTurnParams,
    SingleTurnParams,
)
from deepeval.utils import get_or_create_event_loop, prettify_list

AnyTestCase = Union[LLMTestCase, ConversationalTestCase]

# One entry per judge model call, as the model returned it. Native models
# return an `EvaluationCost`, which also carries that call's token counts.
Costs = List[Optional[float]]

# The fields each kind of test case must have.
_SINGLE_TURN_PARAMS = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
_MULTI_TURN_PARAMS = [MultiTurnParams.ROLE, MultiTurnParams.CONTENT]


@dataclass
class JudgeTool:
    """A tool the judge agent can call while it investigates."""

    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema of the tool's arguments
    fn: Callable[..., Any]


@dataclass(frozen=True)
class CatalogEntry:
    """An evaluator the judge agent can run, and the eval mode it runs in."""

    evaluator_class: Type
    description: EvaluatorDescription
    eval_mode: EvaluatorEvalMode


# When several eval modes can run, the judge prefers the one the user set
# globally, then this order: no model first, then the judge's own LLM.
_MODE_PREFERENCE = [
    EvaluatorEvalMode.DETERMINISTIC,
    EvaluatorEvalMode.LLM,
    EvaluatorEvalMode.HYBRID,
    EvaluatorEvalMode.SYSTEM_ONE,
    EvaluatorEvalMode.DECISION_MODEL,
]


@dataclass
class AgentJudgeRun:
    """What one run of the judge agent produced."""

    verdict: Any = None  # the agent's final verdict, read by `_calculate_score`
    steps: List[str] = field(default_factory=list)  # for verbose logs
    costs: Costs = field(default_factory=list)


class AgentJudge(BaseMetric, BaseConversationalMetric):
    # Both bases, so deepeval runs it on single-turn and conversational test
    # cases alike. `_required_params` is the single-turn minimum.
    _required_params: List[SingleTurnParams] = _SINGLE_TURN_PARAMS
    # Asks deepeval to attach the trace when one exists; without one, a
    # single-turn test case is judged on its fields.
    requires_trace = True
    evaluator_info = EvaluatorInfo(
        summary="Measures whatever you describe in a plain-language prompt, such as whether retrieval is good enough, by having an AI agent decide how to evaluate it: which parts of the test case to inspect and which deepeval evaluators to run, before it gives a verdict. It judges whatever it is given: an AI agent's trace, a conversation, or a single input and output.",
        use_when=[
            "You can say what you want evaluated but not which evaluators, fields or settings would check it.",
            "The check needs investigation a single read cannot do, such as following a long trace step by step or combining several evaluators' results.",
        ],
        avoid_when=[
            "You already know which evaluator checks what you want, such as faithfulness or task_completion; use it directly, which is cheaper and repeatable.",
            "You have exact criteria and one LLM judgment is enough; use g_eval for a single turn or trace, or conversational_g_eval for a conversation.",
        ],
        concern=EvaluatorConcern.GENERAL_PURPOSE,
        targets=[
            EvaluatorTarget.TRAJECTORY,
            EvaluatorTarget.MULTI_TURN,
            EvaluatorTarget.SINGLE_TURN,
        ],
        eval_modes=[EvaluatorEvalMode.LLM],
        score_meaning="1 means the judge agent found the test case fully meets what the prompt asks for; 0 means it does not meet it at all.",
    )

    def __init__(
        self,
        name: str,
        prompt: str,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        decision_model: Optional[Union[str, DeepEvalBaseSystemOneModel]] = None,
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel] = None,
        threshold: float = 0.5,
        max_steps: int = 10,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.name = name
        self.prompt = prompt
        self.model, self.using_native_model = initialize_model(model)
        self.evaluation_model = self.model.get_model_name()
        self.threshold = 1 if strict_mode else threshold
        self.max_steps = max_steps
        self.include_reason = include_reason
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.target: Optional[EvaluatorTarget] = None

        # Settled once, here, so every test case and every run offers the
        # judge agent the same evaluators: an evaluator that cannot run with
        # the configured models is never offered, rather than failing
        # whenever the agent happens to pick it.
        self.decision_model = self._resolve_decision_model(decision_model)
        self.audio_decision_model = self._resolve_audio_decision_model(
            audio_decision_model
        )
        self.available_models = self._available_models()
        self.available_evaluators, self.unavailable_evaluators = (
            self._build_catalog()
        )

    def measure(
        self,
        test_case: AnyTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        target = self._prepare(test_case)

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
                tools = self._build_tools(test_case, target)
                run = self._run_agent(test_case, target, tools)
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
        test_case: AnyTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        target = self._prepare(test_case)

        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            tools = self._build_tools(test_case, target)
            run = await self._a_run_agent(test_case, target, tools)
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

    ##############################################
    # Judging (not implemented yet)
    ##############################################

    def _build_tools(
        self, test_case: AnyTestCase, target: EvaluatorTarget
    ) -> List[JudgeTool]:
        """Build the tools the judge agent can call: ones that inspect what
        it is judging (the test case fields for a single turn, the turns for
        a conversation, the spans for a trace), and ones that run the
        evaluators in `self.available_evaluators`, each in the eval mode its
        entry gives, described to the agent by its `evaluator_info`. Makes no
        model calls. Returns the tools."""
        raise NotImplementedError

    def _run_agent(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
    ) -> AgentJudgeRun:
        """Run the judge agent loop on `self.prompt`: the agent decides how
        to evaluate what the prompt asks for, and each step either calls one
        of `tools` (inspecting the test case or running an evaluator) or
        gives its final verdict, for at most `self.max_steps` steps.
        `target` says what kind of test case it is judging. Returns the
        verdict, a log line per step, and the cost of every model call,
        including calls made by evaluators it ran (empty for non-native
        models)."""
        raise NotImplementedError

    async def _a_run_agent(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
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

    @staticmethod
    def _resolve_decision_model(
        decision_model: Optional[Union[str, DeepEvalBaseSystemOneModel]],
    ) -> Optional[DeepEvalBaseSystemOneModel]:
        """The decision model evaluators may use. One the user passed must
        work, so its errors are raised; the default is optional, so a
        missing key just means none is available."""
        if decision_model is not None:
            return initialize_system_one_model(
                decision_model, EvalMode.SYSTEM_ONE
            )
        try:
            return initialize_system_one_model(None, EvalMode.SYSTEM_ONE)
        except (DeepEvalError, ImportError):
            return None

    @staticmethod
    def _resolve_audio_decision_model(
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel],
    ) -> Optional[DeepEvalBaseAudioDecisionModel]:
        """The audio decision model voice evaluators may use, on the same
        terms as `_resolve_decision_model`."""
        if audio_decision_model is not None:
            return audio_decision_model
        from deepeval.metrics.voice.base_metric import (
            _default_audio_decision_model,
        )

        try:
            return _default_audio_decision_model()
        except (DeepEvalError, ImportError):
            return None

    def _available_models(self) -> FrozenSet[EvaluatorModel]:
        # The judge's own LLM is always there: evaluators it runs use it.
        models = {EvaluatorModel.LLM}
        if self.decision_model is not None:
            models.add(EvaluatorModel.DECISION_MODEL)
        if self.audio_decision_model is not None:
            models.add(EvaluatorModel.AUDIO_DECISION_MODEL)
        return frozenset(models)

    def _build_catalog(
        self,
    ) -> Tuple[Dict[str, CatalogEntry], Dict[str, str]]:
        """Every evaluator the judge agent may run, keyed by tool name, with
        the eval mode it will run in; and every one it may not, with why."""
        available: Dict[str, CatalogEntry] = {}
        unavailable: Dict[str, str] = {}
        for evaluator_class in list_evaluators():
            if issubclass(evaluator_class, AgentJudge):
                continue
            description = describe_evaluator(evaluator_class)
            mode = self._select_eval_mode(evaluator_class, description)
            if mode is None:
                needs = sorted(
                    {
                        m.value
                        for mode in description.info.eval_modes
                        for m in required_models(evaluator_class, mode)
                    }
                    - {m.value for m in self.available_models}
                )
                unavailable[description.name] = (
                    f"needs {' or '.join(needs)}, which is not configured"
                )
                continue
            available[description.name] = CatalogEntry(
                evaluator_class, description, mode
            )
        return available, unavailable

    def _select_eval_mode(
        self, evaluator_class: Type, description: EvaluatorDescription
    ) -> Optional[EvaluatorEvalMode]:
        """The eval mode the judge runs `evaluator_class` in: one the
        configured models can run, preferring the mode the user set
        globally, then `_MODE_PREFERENCE`. `None` when no mode can run. The
        judge passes this mode explicitly, so a global setting the
        configured models cannot run never breaks an evaluator."""
        runnable = [
            mode
            for mode in description.info.eval_modes
            if required_models(evaluator_class, mode) <= self.available_models
        ]
        if not runnable:
            return None
        preferred = self._configured_eval_mode(evaluator_class)
        if preferred in runnable:
            return preferred
        return min(runnable, key=_MODE_PREFERENCE.index)

    @staticmethod
    def _configured_eval_mode(
        evaluator_class: Type,
    ) -> Optional[EvaluatorEvalMode]:
        """The eval mode the user set globally for this kind of evaluator,
        if any."""
        from deepeval.classifiers.base_classifier import BaseClassifier
        from deepeval.metrics.voice.base_metric import BaseVoiceMetric

        settings = get_settings()
        if issubclass(evaluator_class, BaseVoiceMetric):
            mode = normalize_voice_eval_mode(settings.DEEPEVAL_VOICE_EVAL_MODE)
            return EvaluatorEvalMode(mode.value) if mode else None
        mode = normalize_eval_mode(settings.DEEPEVAL_EVAL_MODE)
        if mode is None:
            return None
        if issubclass(evaluator_class, BaseClassifier):
            # Classifiers have no hybrid, and call system_one decision_model.
            return {
                EvalMode.LLM: EvaluatorEvalMode.LLM,
                EvalMode.HYBRID: EvaluatorEvalMode.LLM,
                EvalMode.SYSTEM_ONE: EvaluatorEvalMode.DECISION_MODEL,
            }[mode]
        return EvaluatorEvalMode(mode.value)

    @staticmethod
    def _target_of(test_case: AnyTestCase) -> EvaluatorTarget:
        if isinstance(test_case, ConversationalTestCase):
            return EvaluatorTarget.MULTI_TURN
        if isinstance(getattr(test_case, "_trace_dict", None), Dict):
            return EvaluatorTarget.TRAJECTORY
        return EvaluatorTarget.SINGLE_TURN

    def _prepare(self, test_case: AnyTestCase) -> EvaluatorTarget:
        """Work out what is being judged, check it has what the judge
        needs, and reset this measure's usage counters."""
        target = self._target_of(test_case)
        multimodal = getattr(test_case, "multimodal", False)
        if target is EvaluatorTarget.MULTI_TURN:
            check_conversational_test_case_params(
                test_case,
                _MULTI_TURN_PARAMS,
                self,
                False,
                self.model,
                multimodal,
            )
        elif target is EvaluatorTarget.SINGLE_TURN:
            if not isinstance(test_case, LLMTestCase):
                error_str = (
                    f"The '{self.__name__}' metric judges an LLMTestCase or a "
                    f"ConversationalTestCase, not {type(test_case).__name__}."
                )
                self.error = error_str
                raise MissingTestCaseParamsError(error_str)
            check_llm_test_case_params(
                test_case,
                _SINGLE_TURN_PARAMS,
                None,
                None,
                self,
                self.model,
                multimodal,
            )
        # A trajectory needs nothing beyond the trace that selected it.

        self.target = target
        native = self.using_native_model
        self.evaluation_cost = 0 if native else None
        self.input_tokens = 0 if native else None
        self.output_tokens = 0 if native else None
        return target

    def _accrue_usage(self, costs: Costs) -> None:
        for cost in costs:
            self._accrue_cost(cost)
            accrue_token_usage(self, cost)

    def _final_score(self, run: AgentJudgeRun) -> float:
        score = self._calculate_score(run)
        return 0 if self.strict_mode and score < self.threshold else score

    def _verbose_logs(self, tools: List[JudgeTool], run: AgentJudgeRun) -> str:
        return construct_verbose_logs(
            self,
            steps=[
                f"Prompt:\n{self.prompt}",
                f"Judging: {self.target.value if self.target else None}",
                f"Evaluators available: {len(self.available_evaluators)}",
                "Evaluators unavailable:\n"
                + prettify_list(
                    [
                        f"{k}: {v}"
                        for k, v in self.unavailable_evaluators.items()
                    ]
                ),
                f"Tools:\n{prettify_list([t.name for t in tools])}",
                f"Agent Steps:\n{prettify_list(run.steps)}",
                f"Score: {self.score}\nReason: {self.reason}",
            ],
        )

    @property
    def __name__(self):
        return f"{self.name} [Agent Judge]"
