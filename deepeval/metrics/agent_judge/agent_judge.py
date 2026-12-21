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
(any other ``LLMTestCase``).

The agent works through a small, fixed set of tools rather than one tool per
evaluator: it reads the test case, searches the evaluator catalog, reads one
evaluator's description, and runs it. Unless the judge's model says it cannot
call tools natively (``supports_tool_calling()`` is False), the agent tries
that first; otherwise, or when the model turns tools down, each step is one
structured-output call, so any ``DeepEvalBaseLLM`` works."""

import ast
import asyncio
import inspect
import json
import logging
import types
import typing
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)

from pydantic import BaseModel

from deepeval.config.eval_mode import EvalMode, normalize_eval_mode
from deepeval.config.settings import get_settings
from deepeval.config.voice_eval_mode import normalize_voice_eval_mode
from deepeval.errors import (
    DeepEvalError,
    MissingTestCaseParamsError,
    ToolCallingUnsupportedError,
)
from deepeval.metrics import BaseConversationalMetric, BaseMetric
from deepeval.metrics.agent_judge.schema import AgentAction, JudgeAction
from deepeval.metrics.g_eval.utils import Rubric, validate_and_sort_rubrics
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    a_generate_with_schema_and_extract,
    accrue_token_usage,
    check_conversational_test_case_params,
    check_llm_test_case_params,
    construct_verbose_logs,
    generate_with_schema_and_extract,
    initialize_model,
    initialize_system_one_model,
)
from deepeval.models import (
    DeepEvalBaseAudioDecisionModel,
    DeepEvalBaseLLM,
    DeepEvalBaseSystemOneModel,
    LLMToolCall,
    LLMToolResponse,
)
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorDescription,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorModel,
    EvaluatorOutput,
    EvaluatorSystem,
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
from deepeval.templates import make_template_class
from deepeval.utils import get_or_create_event_loop, prettify_list

logger = logging.getLogger(__name__)

AgentJudgeTemplate = make_template_class("AgentJudge")

AnyTestCase = Union[LLMTestCase, ConversationalTestCase]

# Called with every step of the run so far whenever one starts or ends.
OnStep = Callable[[List[Dict[str, Any]]], None]

_VERDICT_TOOL = "give_verdict"
_FORCE_VERDICT = {"type": "function", "function": {"name": _VERDICT_TOOL}}
_NO_TOOL_CALL = (
    "Call one of your tools, or give your verdict with give_verdict."
)

# The fields each kind of test case must have.
_SINGLE_TURN_PARAMS = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
_MULTI_TURN_PARAMS = [MultiTurnParams.ROLE, MultiTurnParams.CONTENT]

# Conversation-level fields shown alongside the turns.
_CONVERSATION_FIELDS = [
    "scenario",
    "expected_outcome",
    "chatbot_role",
    "user_description",
    "context",
    "metadata",
]

# Keep each tool result, and each field inside one, small enough that a long
# run still fits in the judge's prompt.
_MAX_RESULT_CHARS = 6000
_MAX_FIELD_CHARS = 2000
# A piece of one field read on its own, once JSON-encoded.
_MAX_PAGE_CHARS = 4500
# Rows query_span returns at once unless the agent asks for fewer.
_MAX_QUERY_ROWS = 25
_QUERY_OPS = ["=", "!=", "<", "<=", ">", ">=", "contains"]
# The problems an evaluator flagged that the agent sees, first ones first.
_MAX_FLAGGED = 20
# Event fields that place a problem inside a clip, which the agent cannot use.
_UNSHOWN_EVENT_FIELDS = {"offset_seconds", "mark", "timing_source"}

# Constructor arguments the judge sets itself when it builds an evaluator;
# the agent never sees them.
_JUDGE_SET_ARGUMENTS = {
    "self",
    "model",
    "system_one_model",
    "decision_model",
    "audio_decision_model",
    "stt_model",
    "eval_mode",
    "async_mode",
    "verbose_mode",
    "strict_mode",
    "include_reason",
    "threshold",
    "flaky",
    "evaluation_template",
    "classification_template",
}

_TARGET_DESCRIPTIONS = {
    EvaluatorTarget.SINGLE_TURN: "a single turn: one input and the application's output, plus any other fields the test case has.",
    EvaluatorTarget.TRAJECTORY: "an AI agent's run: its trace of spans (steps, tool calls, LLM calls), plus the test case's input and output.",
    EvaluatorTarget.MULTI_TURN: "a conversation: the turns between a user and the assistant, plus any conversation-level fields.",
}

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
class JudgeTool:
    """A tool the judge agent can call while it investigates. ``fn`` takes
    the parsed arguments and returns something JSON-serialisable;
    ``a_fn`` is its async form, when it has one."""

    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema of the tool's arguments
    fn: Callable[[Dict[str, Any]], Any]
    a_fn: Optional[Callable[[Dict[str, Any]], Awaitable[Any]]] = None


@dataclass(frozen=True)
class ArgumentSpec:
    """A constructor argument the agent may set, and how its JSON value is
    turned into what the constructor expects."""

    name: str
    required: bool
    type: str
    convert: Callable[[Any], Any]


@dataclass(frozen=True)
class CatalogEntry:
    """An evaluator the judge agent can run, the eval mode it runs in, and
    the constructor arguments the agent may set."""

    evaluator_class: Type
    description: EvaluatorDescription
    eval_mode: EvaluatorEvalMode
    arguments: Dict[str, ArgumentSpec]


@dataclass
class AgentJudgeRun:
    """What one run of the judge agent produced."""

    score: Optional[float] = None
    reason: Optional[str] = None
    steps: List[Dict[str, Any]] = field(default_factory=list)
    # The checks the agent recorded, by what each one checked.
    checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Whether the agent called its tools natively rather than through JSON.
    native: bool = False


class AgentJudge(BaseMetric, BaseConversationalMetric):
    # Both bases, so deepeval runs it on single-turn and conversational test
    # cases alike. `_required_params` is the single-turn minimum.
    _required_params: List[SingleTurnParams] = _SINGLE_TURN_PARAMS
    # Asks deepeval to attach the trace when one exists; without one, a
    # single-turn test case is judged on its fields.
    requires_trace = True
    # What one step of the JSON loop returns: a tool call or the verdict.
    _action_schema: Type[AgentAction] = JudgeAction
    # Ends the cross_check tool's description: what a mismatch blocks.
    _cross_check_gate = (
        " A passing verdict cannot follow a check that does not match."
    )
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
        rubric: Optional[List[Rubric]] = None,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        decision_model: Optional[Union[str, DeepEvalBaseSystemOneModel]] = None,
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel] = None,
        threshold: float = 0.5,
        max_steps: int = 20,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
        on_step: Optional[OnStep] = None,
        use_default_decision_models: bool = True,
        evaluation_template: Type[AgentJudgeTemplate] = AgentJudgeTemplate,
    ):
        """`on_step` is called with a copy of every step so far whenever one
        starts or ends, to follow a run while it happens. It must not block.

        With `use_default_decision_models=False`, a `decision_model` or
        `audio_decision_model` that is not passed stays unset, instead of
        being taken from the environment."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.name = name
        self.prompt = prompt
        self.rubric = validate_and_sort_rubrics(rubric)
        self.model, self.using_native_model = initialize_model(model)
        self.evaluation_model = self.model.get_model_name()
        self.threshold = 1 if strict_mode else threshold
        self.max_steps = max_steps
        self.include_reason = include_reason
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.on_step = on_step
        self.evaluation_template = evaluation_template
        self.target: Optional[EvaluatorTarget] = None
        self.steps: List[Dict[str, Any]] = []

        # Settled once, here, so every test case and every run offers the
        # judge agent the same evaluators: an evaluator that cannot run with
        # the configured models is never offered, rather than failing
        # whenever the agent happens to pick it.
        self.decision_model = self._resolve_decision_model(
            decision_model, use_default_decision_models
        )
        self.audio_decision_model = self._resolve_audio_decision_model(
            audio_decision_model, use_default_decision_models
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
                tools = self._build_tools(test_case, target, is_async=False)
                run = self._run_agent(test_case, target, tools)
                self._finish(tools, run)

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
            tools = self._build_tools(test_case, target, is_async=True)
            run = await self._a_run_agent(test_case, target, tools)
            self._finish(tools, run)

            return self.score

    ##############################################
    # Judging
    ##############################################

    def _build_tools(
        self, test_case: AnyTestCase, target: EvaluatorTarget, is_async: bool
    ) -> List[JudgeTool]:
        """The fixed set of tools the judge agent works with: ones that
        inspect what it is judging, and ones that search, describe and run
        the evaluators in `self.available_evaluators`. Makes no model
        calls."""
        tools: List[JudgeTool] = []

        if target is EvaluatorTarget.MULTI_TURN:
            tools.append(
                JudgeTool(
                    name="read_conversation",
                    description="Read the conversation: the turns from `start` to `end` (0-based, end exclusive; all turns by default) and the conversation-level fields. Long turns are cut short: pass `turn` to read one turn's `field` (content by default) in pieces, starting at `offset` (0 by default).",
                    parameters={
                        "type": "object",
                        "properties": {
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                            "turn": {"type": "integer"},
                            "field": {"type": "string"},
                            "offset": {"type": "integer"},
                        },
                    },
                    fn=lambda args: self._read_conversation(test_case, args),
                )
            )
        else:
            fields = _present_fields(test_case)
            tools.append(
                JudgeTool(
                    name="read_test_case",
                    description=f"Read every field the test case has: {', '.join(fields)}. Long fields are cut short: pass `field` to read one field in pieces, starting at `offset` (0 by default).",
                    parameters={
                        "type": "object",
                        "properties": {
                            "field": {"type": "string", "enum": fields},
                            "offset": {"type": "integer"},
                        },
                    },
                    fn=lambda args: self._read_test_case(test_case, args),
                )
            )
        if target is EvaluatorTarget.TRAJECTORY:
            tools.extend(
                [
                    JudgeTool(
                        name="list_spans",
                        description="List the spans in the AI agent's trace, as an outline: each span's id, depth, name and type, and when they are known its start time and status. The first span's start time is when the trace ran.",
                        parameters={"type": "object", "properties": {}},
                        fn=lambda args: self._list_spans(test_case),
                    ),
                    JudgeTool(
                        name="read_span",
                        description="Read one span from the trace by its id from list_spans: its input, output, tool calls and other recorded fields. Long fields are cut short: pass `field` to read one field in pieces, starting at `offset` (0 by default).",
                        parameters={
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "field": {"type": "string"},
                                "offset": {"type": "integer"},
                            },
                            "required": ["id"],
                        },
                        fn=lambda args: self._read_span(test_case, args),
                    ),
                    JudgeTool(
                        name="query_span",
                        description='Query a list inside one span\'s field exactly, instead of reading it page by page: the items under `path` (a dotted path inside the field, such as "results"; the field itself when left out) that meet every condition in `where`, sorted by `sort_by`, with only the `keys` you name. Use it to find the cheapest, latest or largest item, or every item that meets a condition. Keys may be dotted for nested values.',
                        parameters={
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "field": {"type": "string"},
                                "path": {"type": "string"},
                                "where": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "key": {"type": "string"},
                                            "op": {
                                                "type": "string",
                                                "enum": _QUERY_OPS,
                                            },
                                            "value": {"type": "string"},
                                        },
                                        "required": ["key", "op", "value"],
                                    },
                                },
                                "sort_by": {"type": "string"},
                                "descending": {"type": "boolean"},
                                "keys": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "limit": {"type": "integer"},
                                "offset": {"type": "integer"},
                            },
                            "required": ["id", "field"],
                        },
                        fn=lambda args: self._query_span(test_case, args),
                    ),
                ]
            )

        tools.extend(
            [
                JudgeTool(
                    name="find_evaluators",
                    description="Search the deepeval evaluators that can run on what you are judging. Filter by `concern` (what an evaluator checks, e.g. retrieval, grounding, relevance, task_success, tool_use, safety) and `system` (e.g. rag, ai_agent, voice); leave both out to list them all.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "concern": {
                                "type": "string",
                                "enum": [c.value for c in EvaluatorConcern],
                            },
                            "system": {"type": "string"},
                        },
                    },
                    fn=lambda args: self._find_evaluators(
                        test_case, target, args
                    ),
                ),
                JudgeTool(
                    name="describe_evaluator",
                    description="Read one evaluator's full description: when to use it, what its score or labels mean, the test case fields it needs, and the arguments you can or must pass to run_evaluator.",
                    parameters={
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                    fn=lambda args: self._describe_evaluator(args),
                ),
                JudgeTool(
                    name="run_evaluator",
                    description="Run one evaluator on what you are judging and get its score (or label) and reason. Pass any arguments describe_evaluator lists in `arguments`.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["name"],
                    },
                    fn=lambda args: self._run_evaluator(test_case, args),
                    a_fn=lambda args: self._a_run_evaluator(test_case, args),
                ),
                JudgeTool(
                    name="calculate",
                    description='Work out arithmetic and dates exactly instead of in your head. `expression` uses numbers, + - * / ( ), and round(x, digits), abs, min, max and sum, plus days_between("2027-04-02", "2027-05-12") (days from the first date to the second) and add_days("2027-04-02", 45). Dates are YYYY-MM-DD; a date-time keeps only its date.',
                    parameters={
                        "type": "object",
                        "properties": {"expression": {"type": "string"}},
                        "required": ["expression"],
                    },
                    fn=_calculate,
                ),
                JudgeTool(
                    name="cross_check",
                    description='Cross-check one thing the user asked for against the evidence: the `claim` checked (such as "leg 2 seat is a window seat"), what was `stated` or asked, what the evidence `found` (name where), and whether they `matches`. A check recorded again with the same claim replaces the earlier one.'
                    + self._cross_check_gate,
                    parameters={
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "stated": {"type": "string"},
                            "found": {"type": "string"},
                            "matches": {"type": "boolean"},
                        },
                        "required": ["claim", "stated", "found", "matches"],
                    },
                    fn=self._cross_check,
                ),
            ]
        )
        return tools

    def _run_agent(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
    ) -> AgentJudgeRun:
        """Run the judge agent on `self.prompt` for at most `self.max_steps`
        model turns; the last turn must give the verdict. The agent calls its
        tools natively when the model can, and through JSON otherwise,
        including when the provider turns tools down before the first step."""
        run = self._start_run()
        if self._calls_tools_natively():
            try:
                return self._run_native(target, tools, run)
            except ToolCallingUnsupportedError:
                if run.steps:
                    raise
                run.native = False
        return self._run_json(target, tools, run)

    async def _a_run_agent(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
    ) -> AgentJudgeRun:
        """Async `_run_agent`."""
        run = self._start_run()
        if self._calls_tools_natively():
            try:
                return await self._a_run_native(target, tools, run)
            except ToolCallingUnsupportedError:
                if run.steps:
                    raise
                run.native = False
        return await self._a_run_json(target, tools, run)

    def _start_run(self) -> AgentJudgeRun:
        run = AgentJudgeRun()
        # Shared, so the steps taken so far survive a run that fails.
        self.steps = run.steps
        self._checks = run.checks
        return run

    def _calls_tools_natively(self) -> bool:
        # Unknown (None) is still attempted, as G-Eval does for log probs.
        return self.model.supports_tool_calling() is not False

    ##############################################
    # JSON loop
    ##############################################

    def _run_json(
        self,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
        run: AgentJudgeRun,
    ) -> AgentJudgeRun:
        """Each turn the model either names one of `tools` to call or gives
        its verdict, in one structured-output call."""
        by_name = {tool.name: tool for tool in tools}
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            action = generate_with_schema_and_extract(
                metric=self,
                prompt=self._step_prompt(target, tools, run, force),
                schema_cls=self._action_schema,
                extract_schema=lambda s: s,
                extract_json=lambda data: self._action_schema(**data),
            )
            if self._take_verdict(run, action, force):
                return run
            tool, args, error = self._resolve_call(by_name, action)
            entry = self._begin_step(run, action.thought, action.tool, args)
            result = (
                error
                or self._repeated_call_note(run, args)
                or self._call(tool, args)
            )
            self._end_step(run, entry, result)
        raise AssertionError("unreachable: the last step forces a verdict")

    async def _a_run_json(
        self,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
        run: AgentJudgeRun,
    ) -> AgentJudgeRun:
        """Async `_run_json`."""
        by_name = {tool.name: tool for tool in tools}
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            action = await a_generate_with_schema_and_extract(
                metric=self,
                prompt=self._step_prompt(target, tools, run, force),
                schema_cls=self._action_schema,
                extract_schema=lambda s: s,
                extract_json=lambda data: self._action_schema(**data),
            )
            if self._take_verdict(run, action, force):
                return run
            tool, args, error = self._resolve_call(by_name, action)
            entry = self._begin_step(run, action.thought, action.tool, args)
            result = (
                error
                or self._repeated_call_note(run, args)
                or await self._a_call(tool, args)
            )
            self._end_step(run, entry, result)
        raise AssertionError("unreachable: the last step forces a verdict")

    def _step_prompt(
        self,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
        run: AgentJudgeRun,
        force: bool,
    ) -> str:
        return self._get_prompt(
            "next_action",
            prompt=self.prompt,
            target_description=_TARGET_DESCRIPTIONS[target],
            tools=json.dumps(
                [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in tools
                ],
                indent=2,
            ),
            history=(
                json.dumps(run.steps, indent=2, default=str)
                if run.steps
                else "(no steps yet)"
            ),
            rubric=self._rubric_text(),
            has_query=target is EvaluatorTarget.TRAJECTORY,
            force_verdict=force,
        )

    ##############################################
    # Native tool-calling loop
    ##############################################

    def _run_native(
        self,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
        run: AgentJudgeRun,
    ) -> AgentJudgeRun:
        """Each turn the model calls any of `tools`, or `give_verdict` to
        finish, through its own tool calling."""
        run.native = True
        by_name = {tool.name: tool for tool in tools}
        messages = [self._instructions_message(target)]
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            schemas, tool_choice = _native_tools(
                tools, self._verdict_tool_schema(), force
            )
            response, cost = self.model.generate_with_tools(
                messages, schemas, tool_choice
            )
            self._accrue_native(cost)
            messages.append(response.message)
            for call in response.tool_calls:
                if call.name == _VERDICT_TOOL:
                    result = self._take_native_verdict(
                        run, response, call, force
                    )
                    if result is None:
                        return run
                elif force:
                    continue  # only the verdict was offered
                else:
                    tool, args, error = self._resolve_native_call(by_name, call)
                    entry = self._begin_step(
                        run, response.content, call.name, args
                    )
                    result = (
                        error
                        or self._repeated_call_note(run, args)
                        or self._call(tool, args)
                    )
                    self._end_step(run, entry, result)
                messages.append(_tool_message(call, result))
            self._expect_tool_call(response, messages, force)
        raise AssertionError("unreachable: the last step forces a verdict")

    async def _a_run_native(
        self,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
        run: AgentJudgeRun,
    ) -> AgentJudgeRun:
        """Async `_run_native`."""
        run.native = True
        by_name = {tool.name: tool for tool in tools}
        messages = [self._instructions_message(target)]
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            schemas, tool_choice = _native_tools(
                tools, self._verdict_tool_schema(), force
            )
            response, cost = await self.model.a_generate_with_tools(
                messages, schemas, tool_choice
            )
            self._accrue_native(cost)
            messages.append(response.message)
            for call in response.tool_calls:
                if call.name == _VERDICT_TOOL:
                    result = self._take_native_verdict(
                        run, response, call, force
                    )
                    if result is None:
                        return run
                elif force:
                    continue  # only the verdict was offered
                else:
                    tool, args, error = self._resolve_native_call(by_name, call)
                    entry = self._begin_step(
                        run, response.content, call.name, args
                    )
                    result = (
                        error
                        or self._repeated_call_note(run, args)
                        or await self._a_call(tool, args)
                    )
                    self._end_step(run, entry, result)
                messages.append(_tool_message(call, result))
            self._expect_tool_call(response, messages, force)
        raise AssertionError("unreachable: the last step forces a verdict")

    def _instructions_message(self, target: EvaluatorTarget) -> Dict[str, Any]:
        return {
            "role": "user",
            "content": self._get_prompt(
                "instructions",
                prompt=self.prompt,
                target_description=_TARGET_DESCRIPTIONS[target],
                rubric=self._rubric_text(),
                has_query=target is EvaluatorTarget.TRAJECTORY,
                max_steps=self.max_steps,
            ),
        }

    def _accrue_native(self, cost: Optional[float]) -> None:
        if self.using_native_model:
            self._accrue_cost(cost)
            accrue_token_usage(self, cost)

    def _take_native_verdict(
        self,
        run: AgentJudgeRun,
        response: LLMToolResponse,
        call: LLMToolCall,
        force: bool,
    ) -> Optional[Dict[str, str]]:
        """Record the verdict `call` gives and return None, or return the
        error to hand back to the agent when it is malformed."""
        try:
            args = json.loads(call.arguments) if call.arguments else {}
            score = float(args["score"])
        except (ValueError, TypeError, KeyError) as e:
            if force:
                raise self._no_verdict_error() from e
            return {
                "error": f"give_verdict needs a numeric score and a reason: {e!r}"
            }
        reason = args.get("reason")
        band = args.get("band")
        action = JudgeAction(
            thought=response.content or "",
            score=score,
            band=None if band is None else str(band),
            reason=None if reason is None else str(reason),
        )
        if self._take_verdict(run, action, force):
            return None
        return self._verdict_error(action)

    def _resolve_native_call(
        self, by_name: Dict[str, JudgeTool], call: LLMToolCall
    ) -> Tuple[Optional[JudgeTool], Dict[str, Any], Optional[Dict[str, str]]]:
        return self._resolve_call(
            by_name,
            JudgeAction(thought="", tool=call.name, arguments=call.arguments),
        )

    def _expect_tool_call(
        self,
        response: LLMToolResponse,
        messages: List[Dict[str, Any]],
        force: bool,
    ) -> None:
        """After a turn that gave no verdict: fail on the last one, and ask
        for a tool call after one that called none."""
        if force:
            raise self._no_verdict_error()
        if not response.tool_calls:
            messages.append({"role": "user", "content": _NO_TOOL_CALL})

    ##############################################
    # Steps
    ##############################################

    def _take_verdict(
        self, run: AgentJudgeRun, action: AgentAction, force: bool
    ) -> bool:
        """Record the verdict and return True when `action` gives one. With a
        rubric the verdict names a band and its score is kept inside it; on
        the last step a missing band is let through. On the last step
        anything else is an error."""
        verdict = cast(JudgeAction, action)
        band = self._band(verdict.band)
        gives_verdict = (
            verdict.tool is None
            and verdict.score is not None
            and (band is not None or not self.rubric or force)
        )
        if gives_verdict:
            score = min(1.0, max(0.0, float(verdict.score)))
            if band is not None:
                low, high = band.score_range
                score = min(high / 10, max(low / 10, score))
            reason = action.reason
            if self._mismatches() and score >= self.threshold:
                if not force:
                    return False
                band, score = self._failing(score)
                reason = self._mismatch_reason()
            step = {"thought": action.thought, "verdict": score}
            if band is not None:
                step = {**step, "band": _band_label(band)}
            run.score = score
            run.reason = reason
            run.steps.append({**step, "status": "done"})
            self._notify(run)
            return True
        if force:
            raise self._no_verdict_error()
        return False

    def _cross_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        claim = str(args.get("claim") or "").strip()
        if not claim or not isinstance(args.get("matches"), bool):
            return {
                "error": "cross_check needs a `claim` and `matches` true or false."
            }
        self._checks[claim] = {
            "stated": args.get("stated"),
            "found": args.get("found"),
            "matches": args["matches"],
        }
        return {
            "recorded": claim,
            "checks": len(self._checks),
            "not_matching": self._mismatches(),
        }

    def _mismatch_reason(self) -> str:
        found = "; ".join(
            f"{claim} (stated: {check['stated']}; found: {check['found']})"
            for claim, check in self._checks.items()
            if not check["matches"]
        )
        return f"Fails because these checks did not match: {found}."

    def _mismatches(self) -> List[str]:
        return [c for c, v in self._checks.items() if not v["matches"]]

    def _verdict_error(self, action: AgentAction) -> Dict[str, str]:
        """Why `_take_verdict` turned down `action`."""
        verdict = cast(JudgeAction, action)
        if verdict.score is None:
            return {"error": "Call a tool, or give a score."}
        if self.rubric and self._band(verdict.band) is None:
            return {"error": self._band_error()}
        return {"error": self._mismatch_error()}

    def _mismatch_error(self) -> str:
        return (
            f"You recorded checks that do not match: {self._mismatches()}. A "
            "passing verdict cannot stand on them: give a failing verdict, or, "
            "if a check was wrong, record it again with the same claim."
        )

    def _failing(self, score: float) -> Tuple[Optional[Rubric], float]:
        """The highest failing band and score below `self.threshold`, for a
        last-step verdict that passes over a recorded mismatch."""
        failing = [
            b
            for b in self.rubric or []
            if b.score_range[1] / 10 < self.threshold
        ]
        if failing:
            band = max(failing, key=lambda b: b.score_range[1])
            return band, band.score_range[1] / 10
        return None, min(score, max(0.0, self.threshold - 0.01))

    def _band(self, label: Optional[str]) -> Optional[Rubric]:
        if label is None:
            return None
        for band in self.rubric or []:
            if _band_label(band) == str(label).strip():
                return band
        return None

    def _band_error(self) -> str:
        bands = ", ".join(repr(_band_label(band)) for band in self.rubric)
        return f"Give the rubric band your verdict falls in, one of: {bands}."

    def _rubric_text(self) -> Optional[str]:
        if not self.rubric:
            return None
        return "\n".join(
            f"- {_band_label(band)}: {band.expected_outcome}"
            for band in self.rubric
        )

    def _verdict_tool_schema(self) -> Dict[str, Any]:
        if not self.rubric:
            return {
                "type": "function",
                "function": {
                    "name": _VERDICT_TOOL,
                    "description": "Give your verdict, which ends the evaluation: a score from 0 to 1 for how well what you are judging meets what the user asked for (1 fully meets it, 0 does not meet it at all), and a reason that names the evidence it rests on.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "score": {"type": "number"},
                            "reason": {"type": "string"},
                        },
                        "required": ["score", "reason"],
                    },
                },
            }
        return {
            "type": "function",
            "function": {
                "name": _VERDICT_TOOL,
                "description": "Give your verdict, which ends the evaluation: a reason that names the evidence it rests on, the band of the user's rubric whose description that evidence matches, and a score from 0 to 1 inside that band.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string"},
                        "band": {
                            "type": "string",
                            "enum": [_band_label(band) for band in self.rubric],
                        },
                        "score": {"type": "number"},
                    },
                    "required": ["reason", "band", "score"],
                },
            },
        }

    def _no_verdict_error(self) -> DeepEvalError:
        return DeepEvalError(
            f"The '{self.__name__}' judge agent gave no verdict within "
            f"max_steps={self.max_steps}. Raise max_steps, or make the "
            "prompt more specific."
        )

    def _begin_step(
        self,
        run: AgentJudgeRun,
        thought: Optional[str],
        tool: Optional[str],
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        step = {
            "thought": thought or "",
            "tool": tool,
            "arguments": args,
            "status": "running",
        }
        run.steps.append(step)
        self._notify(run)
        return step

    def _end_step(
        self, run: AgentJudgeRun, step: Dict[str, Any], result: Any
    ) -> None:
        step["result"] = _render(result)
        # A span or turn the agent reads can carry its own `error` field.
        failed = (
            isinstance(result, dict)
            and "error" in result
            and (len(result) == 1 or step["tool"] == "run_evaluator")
        )
        step["status"] = "failed" if failed else "done"
        self._notify(run)

    @staticmethod
    def _repeated_call_note(
        run: AgentJudgeRun, args: Dict[str, Any]
    ) -> Optional[Dict[str, str]]:
        """A pointer to an earlier step that made the same call as the step
        just begun and succeeded, so its result is not sent again."""
        tool = run.steps[-1]["tool"]
        if tool == "cross_check":
            return None
        for number, step in enumerate(run.steps[:-1], start=1):
            if (
                step.get("tool") == tool
                and step.get("arguments") == args
                and step.get("status") == "done"
            ):
                return {
                    "note": f"You already made this exact call at step {number}; its result has not changed. Use that result instead of calling again."
                }
        return None

    def _notify(self, run: AgentJudgeRun) -> None:
        if self.on_step is None:
            return
        try:
            self.on_step([dict(step) for step in run.steps])
        except Exception:
            # Following a run must never break it.
            logger.warning("AgentJudge on_step callback failed", exc_info=True)

    def _resolve_call(
        self, by_name: Dict[str, JudgeTool], action: AgentAction
    ) -> Tuple[Optional[JudgeTool], Dict[str, Any], Optional[Dict[str, str]]]:
        """The tool and parsed arguments `action` asks for, or an error to
        hand back to the agent instead."""
        if action.tool is None:
            return None, {}, self._verdict_error(action)
        tool = by_name.get(action.tool)
        if tool is None:
            return (
                None,
                {},
                {
                    "error": f"Unknown tool {action.tool!r}. Tools: {', '.join(by_name)}."
                },
            )
        try:
            args = json.loads(action.arguments) if action.arguments else {}
        except json.JSONDecodeError as e:
            return tool, {}, {"error": f"arguments is not valid JSON: {e}"}
        if not isinstance(args, dict):
            return tool, {}, {"error": "arguments must be a JSON object."}
        return tool, args, None

    @staticmethod
    def _call(tool: JudgeTool, args: Dict[str, Any]) -> Any:
        try:
            return tool.fn(args)
        except Exception as e:  # the agent sees the failure and can recover
            return {"error": f"{type(e).__name__}: {e}"}

    @staticmethod
    async def _a_call(tool: JudgeTool, args: Dict[str, Any]) -> Any:
        try:
            if tool.a_fn is not None:
                return await tool.a_fn(args)
            return tool.fn(args)
        except Exception as e:  # the agent sees the failure and can recover
            return {"error": f"{type(e).__name__}: {e}"}

    ##############################################
    # Tools
    ##############################################

    def _read_test_case(
        self, test_case: LLMTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        present = _present_fields(test_case)
        field = args.get("field")
        if field is None:
            full = {
                name: _jsonable(getattr(test_case, name)) for name in present
            }
            fields: Dict[str, Any] = {
                name: _preview(value) for name, value in full.items()
            }
            if fields != full:
                return {
                    "note": "Some fields are cut short. Read them in full with "
                    "`field`, then `offset`.",
                    **fields,
                }
            return fields
        if field not in present:
            return {
                "error": f"The test case has no {field!r} field. Fields: {', '.join(present)}."
            }
        return {
            "field": field,
            **_page(
                _field_text(test_case, field),
                args,
                f"read_test_case with field {field!r}",
            ),
        }

    def _read_conversation(
        self, test_case: ConversationalTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        turns = test_case.turns or []
        if args.get("turn") is not None:
            return self._read_turn(turns, args)
        start = int(args.get("start") or 0)
        end = int(args["end"]) if args.get("end") is not None else len(turns)
        shown = []
        cut = []
        for i, turn in enumerate(turns[start:end], start=start):
            full = _turn_for_prompt(turn)
            clipped = {k: _preview(v) for k, v in full.items()}
            if clipped != full:
                cut.append(i)
            shown.append({"index": i, **clipped})
        result: Dict[str, Any] = {}
        if cut:
            result["note"] = (
                f"Turns {cut} are cut short. Read one in full with "
                "read_conversation, `turn`, `field` and `offset`."
            )
        result.update(total_turns=len(turns), turns=shown)
        for name in _CONVERSATION_FIELDS:
            value = getattr(test_case, name, None)
            if value not in (None, "", []):
                result[name] = _preview(_jsonable(value))
        return result

    def _list_spans(self, test_case: LLMTestCase) -> List[Dict[str, Any]]:
        return [
            {
                "id": span_id,
                "depth": depth,
                "name": span.get("name"),
                "type": span.get("type"),
                **{
                    key: span[key]
                    for key in ("start_time", "status")
                    if span.get(key) is not None
                },
            }
            for span_id, depth, span in _walk_spans(test_case._trace_dict)
        ]

    def _read_span(
        self, test_case: LLMTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        wanted = str(args.get("id"))
        for span_id, _, span in _walk_spans(test_case._trace_dict):
            if span_id != wanted:
                continue
            body = _jsonable({k: v for k, v in span.items() if k != "children"})
            field = args.get("field")
            if field is not None:
                if field not in body:
                    return {
                        "error": f"Span {wanted!r} has no {field!r} field. Fields: {', '.join(body)}."
                    }
                return {
                    "id": wanted,
                    "field": field,
                    **_page(
                        _as_text(body[field]),
                        args,
                        f"read_span with id {wanted!r} and field {field!r}",
                    ),
                }
            clipped = {k: _preview(v) for k, v in body.items()}
            cut = [k for k in body if clipped[k] != body[k]]
            if cut:
                return {
                    "note": f"Fields {cut} are cut short. Read one in full "
                    f"with read_span, id {wanted!r}, `field` and `offset`.",
                    **clipped,
                }
            return clipped
        return {"error": f"No span with id {wanted!r}; call list_spans."}

    def _query_span(
        self, test_case: LLMTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        wanted = str(args.get("id"))
        span = next(
            (
                s
                for i, _, s in _walk_spans(test_case._trace_dict)
                if i == wanted
            ),
            None,
        )
        if span is None:
            return {"error": f"No span with id {wanted!r}; call list_spans."}
        field = args.get("field")
        if field not in span or field == "children":
            fields = [k for k in span if k != "children"]
            return {
                "error": f"Span {wanted!r} has no {field!r} field. Fields: {', '.join(fields)}."
            }
        value = _jsonable(span[field])
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return {
                    "error": f"Field {field!r} is text, not JSON; read it with read_span."
                }
        path = args.get("path")
        if path:
            for part in str(path).split("."):
                value = _lookup(value, part)
                if value is _MISSING:
                    return {"error": f"No {path!r} in field {field!r}."}
        if not isinstance(value, list):
            keys = list(value) if isinstance(value, dict) else []
            return {
                "error": f"{path or field!r} is not a list. Point `path` at a list"
                + (f"; keys here: {', '.join(keys)}." if keys else ".")
            }
        rows = value
        for condition in args.get("where") or []:
            op = condition.get("op")
            if op not in _QUERY_OPS:
                return {
                    "error": f"Unknown op {op!r}. Ops: {', '.join(_QUERY_OPS)}."
                }
            rows = [
                r
                for r in rows
                if _holds(
                    _get(r, condition.get("key")), op, condition.get("value")
                )
            ]
        sort_by = args.get("sort_by")
        if sort_by:
            present = [r for r in rows if _get(r, sort_by) is not _MISSING]
            absent = [r for r in rows if _get(r, sort_by) is _MISSING]
            present.sort(
                key=lambda r: _sort_key(_get(r, sort_by)),
                reverse=bool(args.get("descending")),
            )
            rows = present + absent
        keys = args.get("keys")
        if keys:
            rows = [
                {k: v for k in keys if (v := _get(r, k)) is not _MISSING}
                for r in rows
            ]
        offset = max(int(args.get("offset") or 0), 0)
        limit = max(
            min(int(args.get("limit") or _MAX_QUERY_ROWS), _MAX_QUERY_ROWS), 1
        )
        page = rows[offset : offset + limit]
        while page and len(json.dumps(page, default=str)) > _MAX_PAGE_CHARS:
            page = page[:-1]
        result: Dict[str, Any] = {}
        end = offset + len(page)
        if end < len(rows):
            result["note"] = (
                f"{len(rows) - end} more matching items: call query_span again with offset {end}, or name fewer `keys`."
            )
        result.update(
            matched=len(rows), of=len(value), offset=offset, items=page
        )
        return result

    @staticmethod
    def _read_turn(turns: List[Any], args: Dict[str, Any]) -> Dict[str, Any]:
        index = int(args["turn"])
        if not 0 <= index < len(turns):
            return {
                "error": f"No turn {index}; the conversation has {len(turns)} turns."
            }
        fields = _turn_for_prompt(turns[index])
        field = args.get("field") or "content"
        if field not in fields:
            return {
                "error": f"Turn {index} has no {field!r} field. Fields: {', '.join(fields)}."
            }
        return {
            "turn": index,
            "field": field,
            **_page(
                _as_text(fields[field]),
                args,
                f"read_conversation with turn {index} and field {field!r}",
            ),
        }

    def _compatible(
        self,
        entry: CatalogEntry,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
    ) -> Tuple[bool, List[str]]:
        """Whether `entry` can judge `target`, and the test case fields it
        needs that this test case lacks."""
        targets = entry.description.targets
        if target is EvaluatorTarget.MULTI_TURN:
            fits = EvaluatorTarget.MULTI_TURN in targets
        elif target is EvaluatorTarget.TRAJECTORY:
            # A traced test case still has its own input and output.
            fits = bool(
                {EvaluatorTarget.TRAJECTORY, EvaluatorTarget.SINGLE_TURN}
                & set(targets)
            )
        else:
            fits = EvaluatorTarget.SINGLE_TURN in targets
        missing = []
        if fits:
            if target is EvaluatorTarget.MULTI_TURN:
                missing = _missing_conversation_params(
                    test_case, entry.description.required_params
                )
            else:
                missing = [
                    p
                    for p in entry.description.required_params
                    if getattr(test_case, p, None) in (None, "", [])
                ]
        return fits, missing

    def _find_evaluators(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        args: Dict[str, Any],
    ) -> Dict[str, Any]:
        concern, system = args.get("concern"), args.get("system")
        concerns = [c.value for c in EvaluatorConcern]
        systems = [s.value for s in EvaluatorSystem]
        if concern and concern not in concerns:
            return {"error": self._unknown_filter("concern", concern, concerns)}
        if system and system not in systems:
            return {"error": self._unknown_filter("system", system, systems)}
        found, lacking = [], {}
        for name, entry in self.available_evaluators.items():
            info = entry.description.info
            if concern and info.concern.value != concern:
                continue
            if system and system not in [s.value for s in info.systems]:
                continue
            fits, missing = self._compatible(entry, test_case, target)
            if not fits:
                continue
            if missing:
                lacking[name] = missing
                continue
            found.append(
                {
                    "name": name,
                    "output": entry.description.output.value,
                    "concern": info.concern.value,
                    "systems": [s.value for s in info.systems] or "any",
                    "summary": info.summary,
                }
            )
        result: Dict[str, Any] = {"evaluators": found}
        if lacking:
            result["cannot_run_on_this_test_case"] = {
                name: f"needs {', '.join(missing)}"
                for name, missing in lacking.items()
            }
        return result

    def _unknown_filter(self, key: str, value: str, valid: List[str]) -> str:
        message = f"Unknown {key} {value!r}. Use one of: {', '.join(valid)}; or leave it out to list every evaluator."
        if value in self.available_evaluators:
            message = (
                f"{value!r} is an evaluator, not a {key}: call describe_evaluator or run_evaluator with name {value!r}. "
                + message
            )
        return message

    def _describe_evaluator(self, args: Dict[str, Any]) -> Dict[str, Any]:
        entry = self._entry(args)
        d, info = entry.description, entry.description.info
        result: Dict[str, Any] = {
            "name": d.name,
            "summary": info.summary,
            "use_when": info.use_when,
            "avoid_when": info.avoid_when,
            "output": d.output.value,
            "targets": [t.value for t in d.targets],
            "required_fields": d.required_params,
            "eval_mode": {
                "value": entry.eval_mode.value,
                "behaviour": info.eval_mode_notes.get(entry.eval_mode),
            },
            "arguments": {
                spec.name: {"required": spec.required, "type": spec.type}
                for spec in entry.arguments.values()
            },
        }
        if d.output is EvaluatorOutput.SCORE:
            result["score_meaning"] = info.score_meaning
            result["higher_is_better"] = info.higher_is_better
        else:
            result["labels"] = [
                {"name": l.name, "description": l.description}
                for l in d.labels or []
            ]
        return result

    def _run_evaluator(
        self, test_case: AnyTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        evaluator = self._build_evaluator(args, is_async=False)
        if _is_classifier(evaluator):
            evaluator.classify(test_case, **_quiet(evaluator.classify))
        else:
            evaluator.measure(test_case, **_quiet(evaluator.measure))
        return self._evaluator_result(evaluator)

    async def _a_run_evaluator(
        self, test_case: AnyTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        evaluator = self._build_evaluator(args, is_async=True)
        if _is_classifier(evaluator):
            await evaluator.a_classify(
                test_case, **_quiet(evaluator.a_classify)
            )
        else:
            await evaluator.a_measure(test_case, **_quiet(evaluator.a_measure))
        return self._evaluator_result(evaluator)

    def _entry(self, args: Dict[str, Any]) -> CatalogEntry:
        name = args.get("name")
        entry = self.available_evaluators.get(name)
        if entry is None:
            reason = self.unavailable_evaluators.get(name)
            raise ValueError(
                f"{name!r} cannot run here: {reason}."
                if reason
                else f"No evaluator named {name!r}; call find_evaluators."
            )
        return entry

    def _build_evaluator(self, args: Dict[str, Any], is_async: bool) -> Any:
        """An evaluator instance from the agent's `run_evaluator` call, with
        the judge's models and the catalog's eval mode."""
        entry = self._entry(args)
        given = args.get("arguments") or {}
        if not isinstance(given, dict):
            raise ValueError("arguments must be a JSON object.")
        unknown = sorted(set(given) - set(entry.arguments))
        if unknown:
            raise ValueError(
                f"Unknown arguments {unknown}; describe_evaluator lists the ones it takes."
            )
        missing = sorted(
            spec.name
            for spec in entry.arguments.values()
            if spec.required and spec.name not in given
        )
        if missing:
            raise ValueError(f"Missing required arguments {missing}.")

        kwargs = {
            name: entry.arguments[name].convert(value)
            for name, value in given.items()
        }
        cls = entry.evaluator_class
        params = inspect.signature(cls.__init__).parameters
        needs = required_models(cls, entry.eval_mode)
        if "model" in params and EvaluatorModel.LLM in needs:
            kwargs["model"] = self.model
        if EvaluatorModel.DECISION_MODEL in needs:
            for name in ("system_one_model", "decision_model"):
                if name in params:
                    kwargs[name] = self.decision_model
        if (
            "audio_decision_model" in params
            and EvaluatorModel.AUDIO_DECISION_MODEL in needs
        ):
            kwargs["audio_decision_model"] = self.audio_decision_model
        if "eval_mode" in params:
            kwargs["eval_mode"] = entry.eval_mode.value
        if "async_mode" in params:
            kwargs["async_mode"] = is_async
        if "verbose_mode" in params:
            kwargs["verbose_mode"] = False
        return cls(**kwargs)

    def _evaluator_result(self, evaluator: Any) -> Dict[str, Any]:
        """What the agent sees from a run, after folding the run's cost and
        tokens into the judge's own."""
        cost = getattr(evaluator, "evaluation_cost", None)
        if cost is not None:
            self._accrue_cost(cost)
        elif getattr(evaluator, "model", None) is not None and not getattr(
            evaluator, "using_native_model", True
        ):
            # A model call with unknown pricing makes the total unknown.
            self.evaluation_cost = None
        self._accrue_tokens(
            getattr(evaluator, "input_tokens", None),
            getattr(evaluator, "output_tokens", None),
        )

        # Leaves out `success`: it is the evaluator's own threshold, not the
        # user's, so the agent would take it as the verdict.
        result: Dict[str, Any] = {}
        if _is_classifier(evaluator):
            result["label"] = evaluator.label
        else:
            result["score"] = evaluator.score
        result["reason"] = evaluator.reason
        flagged = _flagged(evaluator)
        if flagged:
            result["flagged"] = flagged[:_MAX_FLAGGED]
            if len(flagged) > _MAX_FLAGGED:
                result["flagged_total"] = len(flagged)
        if evaluator.error:
            result["error"] = evaluator.error
        return result

    ##############################################
    # Lifecycle
    ##############################################

    def _finish(self, tools: List[JudgeTool], run: AgentJudgeRun) -> None:
        score = run.score
        self.score = 0 if self.strict_mode and score < self.threshold else score
        self.reason = run.reason if self.include_reason else None
        self.success = self.is_successful()
        self.verbose_logs = self._verbose_logs(tools, run)

    @staticmethod
    def _resolve_decision_model(
        decision_model: Optional[Union[str, DeepEvalBaseSystemOneModel]],
        use_default: bool,
    ) -> Optional[DeepEvalBaseSystemOneModel]:
        """The decision model evaluators may use. One the user passed must
        work, so its errors are raised; the default is optional, so a
        missing key just means none is available."""
        if decision_model is not None:
            return initialize_system_one_model(
                decision_model, EvalMode.SYSTEM_ONE
            )
        if not use_default:
            return None
        try:
            return initialize_system_one_model(None, EvalMode.SYSTEM_ONE)
        except (DeepEvalError, ImportError):
            return None

    @staticmethod
    def _resolve_audio_decision_model(
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel],
        use_default: bool,
    ) -> Optional[DeepEvalBaseAudioDecisionModel]:
        """The audio decision model voice evaluators may use, on the same
        terms as `_resolve_decision_model`."""
        if audio_decision_model is not None:
            return audio_decision_model
        if not use_default:
            return None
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
        the eval mode it will run in and the arguments the agent may set; and
        every one it may not, with why."""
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
            arguments, unsupported = _constructor_arguments(evaluator_class)
            if unsupported:
                unavailable[description.name] = (
                    "needs constructor arguments the judge cannot build from "
                    f"JSON: {', '.join(unsupported)}"
                )
                continue
            available[description.name] = CatalogEntry(
                evaluator_class, description, mode, arguments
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
        self.steps = []
        native = self.using_native_model
        self.evaluation_cost = 0 if native else None
        self.input_tokens = 0 if native else None
        self.output_tokens = 0 if native else None
        return target

    def _verbose_logs(self, tools: List[JudgeTool], run: AgentJudgeRun) -> str:
        steps = []
        for i, step in enumerate(run.steps, start=1):
            if "verdict" in step:
                band = f" (band {step['band']})" if "band" in step else ""
                steps.append(f"{i}. verdict {step['verdict']}{band}")
            else:
                result = step["result"]
                steps.append(
                    f"{i}. {step['tool']}({json.dumps(step['arguments'], default=str)})"
                    f" -> {result[:200]}{'…' if len(result) > 200 else ''}"
                )
        return construct_verbose_logs(
            self,
            steps=[
                f"Prompt:\n{self.prompt}",
                f"Rubric:\n{self._rubric_text()}",
                f"Judging: {self.target.value if self.target else None}",
                f"Tool calls: {'native' if run.native else 'JSON'}",
                f"Evaluators available: {len(self.available_evaluators)}",
                "Evaluators unavailable:\n"
                + prettify_list(
                    [
                        f"{k}: {v}"
                        for k, v in self.unavailable_evaluators.items()
                    ]
                ),
                f"Agent Steps:\n{prettify_list(steps)}",
                f"Score: {self.score}\nReason: {self.reason}",
            ],
        )

    @property
    def __name__(self):
        return f"{self.name} [Agent Judge]"


##############################################
# Helpers
##############################################


def _tool_schema(tool: JudgeTool) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _native_tools(
    tools: List[JudgeTool], verdict: Dict[str, Any], force: bool
) -> Tuple[List[Dict[str, Any]], Union[str, Dict[str, Any]]]:
    """The tools to offer this turn and the tool choice. The last turn
    offers only `give_verdict`, and requires it."""
    if force:
        return [verdict], _FORCE_VERDICT
    return [*(_tool_schema(t) for t in tools), verdict], "required"


def _band_label(rubric: Rubric) -> str:
    low, high = rubric.score_range
    if low == high:
        return f"{low / 10:g}"
    return f"{low / 10:g} to {high / 10:g}"


def _tool_message(call: LLMToolCall, result: Any) -> Dict[str, Any]:
    return {"role": "tool", "tool_call_id": call.id, "content": _render(result)}


def _flagged(evaluator: Any) -> List[Dict[str, Any]]:
    """The problems `evaluator` flagged, such as each slow reply's turn and
    delay, so the agent can weigh each one against what the user asked."""
    breakdown = getattr(evaluator, "score_breakdown", None)
    events = breakdown.get("events") if isinstance(breakdown, dict) else None
    return [
        {k: v for k, v in event.items() if k not in _UNSHOWN_EVENT_FIELDS}
        for event in events or []
        if isinstance(event, dict)
    ]


def _is_classifier(evaluator: Any) -> bool:
    from deepeval.classifiers.base_classifier import BaseClassifier

    return isinstance(evaluator, BaseClassifier)


def _quiet(method: Callable) -> Dict[str, Any]:
    """Keyword arguments that hide an evaluator's own progress indicator,
    when its measure method takes them."""
    params = inspect.signature(method).parameters
    return {"_show_indicator": False} if "_show_indicator" in params else {}


# Conversation fields stored on each turn rather than on the test case.
_TURN_LEVEL_PARAMS = {
    "role",
    "content",
    "retrieval_context",
    "tools_called",
    "audio",
    "provider_transcript",
    "mcp_tools_called",
    "mcp_resources_called",
    "mcp_prompts_called",
}


def _missing_conversation_params(
    test_case: ConversationalTestCase, required_params: List[str]
) -> List[str]:
    """Required fields this conversation lacks. Turn fields such as
    `retrieval_context` live on the turns, so they are missing only when no
    turn has them."""
    missing = []
    turns = test_case.turns or []
    for param in required_params:
        if param in ("role", "content"):
            continue
        if param == "retrieval_context":
            # Turn RAG metrics read this from assistant turns only.
            if not any(
                turn.role != "user" and turn.retrieval_context is not None
                for turn in turns
            ):
                missing.append(param)
            continue
        if param in _TURN_LEVEL_PARAMS:
            if not any(
                getattr(turn, param, None) is not None for turn in turns
            ):
                missing.append(param)
            continue
        # Match check_conversational_test_case_params: a field is missing
        # only when it is None. expected_tools=[] is valid and means the
        # assistant should not have called any tools.
        if getattr(test_case, param, None) is None:
            missing.append(param)
    return missing


def _present_fields(test_case: LLMTestCase) -> List[str]:
    return [
        param.value
        for param in SingleTurnParams
        if getattr(test_case, param.value, None) not in (None, "", [])
    ]


def _field_text(test_case: LLMTestCase, field: str) -> str:
    return _as_text(_jsonable(getattr(test_case, field)))


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def _page(text: str, args: Dict[str, Any], call: str) -> Dict[str, Any]:
    """One piece of `text` from `args`' offset. The note comes first, so it
    survives a result cut short, and names `call` to read on."""
    offset = max(int(args.get("offset") or 0), 0)
    piece = text[offset : offset + _MAX_PAGE_CHARS]
    # Quotes and newlines grow when the result is encoded; keep the page
    # inside the result limit once they have.
    while len(json.dumps(piece)) - 2 > _MAX_PAGE_CHARS:
        encoded = len(json.dumps(piece)) - 2
        piece = piece[: len(piece) * _MAX_PAGE_CHARS // encoded]
    end = offset + len(piece)
    result: Dict[str, Any] = {}
    if end < len(text):
        result["note"] = (
            f"{len(text) - end} more characters. This is not the whole "
            f"field: call {call} and offset {end} to read on."
        )
        result["next_offset"] = end
    result.update(offset=offset, total_chars=len(text), text=piece)
    return result


def _turn_for_prompt(turn: Any) -> Dict[str, Any]:
    """A turn's fields without its audio bytes, which would fill the
    result; `has_audio` says whether voice evaluators can hear it."""
    fields = _jsonable(turn)
    fields.pop("provider_transcript", None)
    if fields.pop("audio", None) is not None:
        fields["has_audio"] = True
    return fields


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump(mode="json", exclude_none=True)
        except Exception:
            dumped = value.model_dump(exclude_none=True)
        return {k: v for k, v in dumped.items() if not k.startswith("_")}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _preview(value: Any) -> Any:
    """`value` as it is when short; otherwise the start of its text, so a
    long list or object is cut like a long string rather than dropped."""
    text = _as_text(value)
    if len(text) <= _MAX_FIELD_CHARS:
        return value
    cut = len(text) - _MAX_FIELD_CHARS
    return text[:_MAX_FIELD_CHARS] + f"… ({cut} more characters)"


def _render(result: Any) -> str:
    text = json.dumps(result, default=str)
    if len(text) > _MAX_RESULT_CHARS:
        cut = len(text) - _MAX_RESULT_CHARS
        text = (
            text[:_MAX_RESULT_CHARS] + f"… (truncated, {cut} more characters)"
        )
    return text


_MISSING = object()


def _as_date(value: Any) -> date:
    return date.fromisoformat(str(value).strip()[:10])


def _round(value: Any, digits: Any = 0) -> Any:
    if not -15 <= int(digits) <= 15:
        raise ValueError("round digits must be between -15 and 15")
    return round(value, int(digits))


_CALC_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "round": _round,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": lambda *xs: sum(
        xs[0] if len(xs) == 1 and isinstance(xs[0], list) else xs
    ),
    "days_between": lambda a, b: (_as_date(b) - _as_date(a)).days,
    "add_days": lambda d, n: (_as_date(d) + timedelta(days=int(n))).isoformat(),
}
_CALC_OPS: Dict[type, Callable[..., Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: a,
}


def _calc(node: ast.AST) -> Any:
    """Evaluates the small expression language `calculate` offers; anything
    else is refused rather than run."""
    if isinstance(node, ast.Expression):
        return _calc(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float, str))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.List):
        return [_calc(e) for e in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in _CALC_OPS:
        return _CALC_OPS[type(node.op)](
            _calc_number(node.left), _calc_number(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_OPS:
        return _CALC_OPS[type(node.op)](_calc_number(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _CALC_FUNCTIONS
        and not node.keywords
    ):
        return _CALC_FUNCTIONS[node.func.id](*[_calc(a) for a in node.args])
    raise ValueError(f"not allowed: {ast.unparse(node)[:80]}")


def _calc_number(node: ast.AST) -> Any:
    value = _calc(node)
    if not isinstance(value, (int, float)):
        raise ValueError(f"only numbers take + - * /, not {value!r}"[:120])
    return value


def _calculate(args: Dict[str, Any]) -> Dict[str, Any]:
    expression = str(args.get("expression") or "")
    if len(expression) > 500:
        return {"error": "Keep the expression under 500 characters."}
    try:
        value = _calc(ast.parse(expression, mode="eval"))
    except (
        SyntaxError,
        ValueError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
    ) as e:
        return {
            "error": f"Could not calculate {expression!r}: {e}. Functions: {', '.join(_CALC_FUNCTIONS)}."
        }
    if isinstance(value, float):
        value = round(value, 10)
    return {"expression": expression, "result": value}


def _lookup(value: Any, part: str) -> Any:
    if isinstance(value, dict):
        return value.get(part, _MISSING)
    if isinstance(value, list) and part.lstrip("-").isdigit():
        i = int(part)
        return value[i] if -len(value) <= i < len(value) else _MISSING
    return _MISSING


def _get(row: Any, key: Optional[str]) -> Any:
    value = row
    for part in str(key or "").split("."):
        value = _lookup(value, part)
        if value is _MISSING:
            break
    return value


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _holds(actual: Any, op: str, expected: Any) -> bool:
    """Whether `actual` meets `op` against `expected`, compared as numbers
    when both are numbers, otherwise as text, case ignored."""
    if actual is _MISSING:
        return op == "!="
    if op == "contains":
        return str(expected).lower() in _as_text(actual).lower()
    a, e = _number(actual), _number(expected)
    if a is None or e is None:
        a, e = _as_text(actual).lower(), str(expected).lower()
    return {
        "=": a == e,
        "!=": a != e,
        "<": a < e,
        "<=": a <= e,
        ">": a > e,
        ">=": a >= e,
    }[op]


def _sort_key(value: Any) -> Tuple[int, Any]:
    number = _number(value)
    return (0, number) if number is not None else (1, _as_text(value))


def _walk_spans(trace: Optional[Dict[str, Any]], span_id: str = "0", depth=0):
    """Every span in `trace` as (id, depth, span), depth first. Ids are paths
    such as "0.2.1"."""
    if not isinstance(trace, dict):
        return
    yield span_id, depth, trace
    for i, child in enumerate(trace.get("children") or []):
        yield from _walk_spans(child, f"{span_id}.{i}", depth + 1)


def _constructor_arguments(
    evaluator_class: Type,
) -> Tuple[Dict[str, ArgumentSpec], List[str]]:
    """The constructor arguments the agent may set on `evaluator_class`, and
    the required ones it cannot build from JSON."""
    signature = inspect.signature(evaluator_class.__init__)
    try:
        hints = typing.get_type_hints(evaluator_class.__init__)
    except Exception:
        hints = {}
    specs: Dict[str, ArgumentSpec] = {}
    unsupported: List[str] = []
    for name, param in signature.parameters.items():
        if (
            name in _JUDGE_SET_ARGUMENTS
            or name.startswith("_")
            or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
        ):
            continue
        required = param.default is inspect.Parameter.empty
        annotation = hints.get(name, param.annotation)
        built = _converter(annotation)
        if built is None:
            if required:
                unsupported.append(name)
            continue
        type_name, convert = built
        specs[name] = ArgumentSpec(name, required, type_name, convert)
    return specs, unsupported


def _converter(annotation: Any) -> Optional[Tuple[str, Callable[[Any], Any]]]:
    """How to turn a JSON value into `annotation`: a short type description
    and a converter, or `None` when JSON cannot express it."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return "any JSON value", lambda v: v
    if annotation is type(None):
        return "null", lambda v: v
    if annotation in (str, int, float):
        return annotation.__name__, annotation
    if annotation is bool:

        def to_bool(v):
            if not isinstance(v, bool):
                raise ValueError(f"expected true or false, got {v!r}")
            return v

        return "bool", to_bool
    if (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and annotation is not BaseModel
    ):
        # A specific model, such as ToolCall, is built from a JSON object. A
        # bare BaseModel means "a schema class", which JSON cannot give.
        return f"{annotation.__name__} object", annotation.model_validate
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        values = [e.value for e in annotation]
        return f"one of {values}", annotation

    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Literal:

        def to_literal(v):
            if v not in args:
                raise ValueError(f"expected one of {list(args)}, got {v!r}")
            return v

        return f"one of {list(args)}", to_literal
    if origin is Union or origin is getattr(types, "UnionType", None):
        options = [a for a in args if a is not type(None)]
        built = [_converter(a) for a in options]
        if any(b is None for b in built):
            return None
        if len(built) == 1:
            return built[0]

        def to_union(v):
            for _, convert in built:
                try:
                    return convert(v)
                except Exception:
                    continue
            raise ValueError(
                f"{v!r} does not fit {' or '.join(t for t, _ in built)}"
            )

        return " or ".join(t for t, _ in built), to_union
    if origin in (list, typing.List, tuple, typing.Sequence) or (
        origin is not None and getattr(origin, "__name__", "") == "Sequence"
    ):
        inner = _converter(args[0]) if args else ("any JSON value", lambda v: v)
        if inner is None:
            return None
        type_name, convert = inner

        def to_list(v):
            if not isinstance(v, list):
                raise ValueError(f"expected a list, got {v!r}")
            return [convert(x) for x in v]

        return f"list of {type_name}", to_list
    if origin in (dict, typing.Dict):
        return "object", lambda v: v
    return None
