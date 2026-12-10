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
evaluator's description, and runs it. Each step is one structured-output call
to the judge's model, so any ``DeepEvalBaseLLM`` works."""

import asyncio
import inspect
import json
import types
import typing
from dataclasses import dataclass, field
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
)

from pydantic import BaseModel

from deepeval.config.eval_mode import EvalMode, normalize_eval_mode
from deepeval.config.settings import get_settings
from deepeval.config.voice_eval_mode import normalize_voice_eval_mode
from deepeval.errors import DeepEvalError, MissingTestCaseParamsError
from deepeval.metrics import BaseConversationalMetric, BaseMetric
from deepeval.metrics.agent_judge.schema import JudgeAction
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    a_generate_with_schema_and_extract,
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
)
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorDescription,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorModel,
    EvaluatorOutput,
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
                    description="Read the conversation: the turns from `start` to `end` (0-based, end exclusive; all turns by default) and the conversation-level fields.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                        },
                    },
                    fn=lambda args: self._read_conversation(test_case, args),
                )
            )
        else:
            tools.append(
                JudgeTool(
                    name="read_test_case",
                    description="Read every field the test case has, such as input, actual_output, expected_output, retrieval_context and tools_called.",
                    parameters={"type": "object", "properties": {}},
                    fn=lambda args: self._read_test_case(test_case),
                )
            )
        if target is EvaluatorTarget.TRAJECTORY:
            tools.extend(
                [
                    JudgeTool(
                        name="list_spans",
                        description="List the spans in the AI agent's trace, as an outline: each span's id, depth, name and type.",
                        parameters={"type": "object", "properties": {}},
                        fn=lambda args: self._list_spans(test_case),
                    ),
                    JudgeTool(
                        name="read_span",
                        description="Read one span from the trace by its id from list_spans: its input, output, tool calls and other recorded fields.",
                        parameters={
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                            "required": ["id"],
                        },
                        fn=lambda args: self._read_span(test_case, args),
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
            ]
        )
        return tools

    def _run_agent(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
    ) -> AgentJudgeRun:
        """Run the judge agent loop on `self.prompt`: each step the model
        either calls one of `tools` or gives its verdict, for at most
        `self.max_steps` steps; the last step must be a verdict."""
        run = AgentJudgeRun()
        by_name = {tool.name: tool for tool in tools}
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            action = generate_with_schema_and_extract(
                metric=self,
                prompt=self._step_prompt(target, tools, run, force),
                schema_cls=JudgeAction,
                extract_schema=lambda s: s,
                extract_json=lambda data: JudgeAction(**data),
            )
            if self._take_verdict(run, action, force):
                return run
            tool, args, error = self._resolve_call(by_name, action)
            result = error if error is not None else self._call(tool, args)
            self._record(run, action, args, result)
        raise AssertionError("unreachable: the last step forces a verdict")

    async def _a_run_agent(
        self,
        test_case: AnyTestCase,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
    ) -> AgentJudgeRun:
        """Async `_run_agent`."""
        run = AgentJudgeRun()
        by_name = {tool.name: tool for tool in tools}
        for step in range(self.max_steps):
            force = step == self.max_steps - 1
            action = await a_generate_with_schema_and_extract(
                metric=self,
                prompt=self._step_prompt(target, tools, run, force),
                schema_cls=JudgeAction,
                extract_schema=lambda s: s,
                extract_json=lambda data: JudgeAction(**data),
            )
            if self._take_verdict(run, action, force):
                return run
            tool, args, error = self._resolve_call(by_name, action)
            result = (
                error if error is not None else await self._a_call(tool, args)
            )
            self._record(run, action, args, result)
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
            template_class="AgentJudge",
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
            force_verdict=force,
        )

    def _take_verdict(
        self, run: AgentJudgeRun, action: JudgeAction, force: bool
    ) -> bool:
        """Record the verdict and return True when `action` gives one. On the
        last step anything else is an error."""
        if action.tool is None and action.score is not None:
            run.score = min(1.0, max(0.0, float(action.score)))
            run.reason = action.reason
            run.steps.append({"thought": action.thought, "verdict": run.score})
            return True
        if force:
            raise DeepEvalError(
                f"The '{self.__name__}' judge agent gave no verdict within "
                f"max_steps={self.max_steps}. Raise max_steps, or make the "
                "prompt more specific."
            )
        return False

    @staticmethod
    def _resolve_call(
        by_name: Dict[str, JudgeTool], action: JudgeAction
    ) -> Tuple[Optional[JudgeTool], Dict[str, Any], Optional[Dict[str, str]]]:
        """The tool and parsed arguments `action` asks for, or an error to
        hand back to the agent instead."""
        if action.tool is None:
            return None, {}, {"error": "Call a tool, or give a score."}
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

    @staticmethod
    def _record(
        run: AgentJudgeRun,
        action: JudgeAction,
        args: Dict[str, Any],
        result: Any,
    ) -> None:
        run.steps.append(
            {
                "thought": action.thought,
                "tool": action.tool,
                "arguments": args,
                "result": _render(result),
            }
        )

    ##############################################
    # Tools
    ##############################################

    def _read_test_case(self, test_case: LLMTestCase) -> Dict[str, Any]:
        fields = {}
        for param in SingleTurnParams:
            value = getattr(test_case, param.value, None)
            if value not in (None, "", []):
                fields[param.value] = _clip(_jsonable(value))
        return fields

    def _read_conversation(
        self, test_case: ConversationalTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        turns = test_case.turns or []
        raw_start = args.get("start")
        raw_end = args.get("end")
        start, end, _ = slice(
            None if raw_start is None else int(raw_start),
            None if raw_end is None else int(raw_end),
        ).indices(len(turns))
        result: Dict[str, Any] = {
            "total_turns": len(turns),
            "turns": [
                {"index": i, **_clip(_jsonable(turn))}
                for i, turn in enumerate(turns[start:end], start=start)
            ],
        }
        for name in _CONVERSATION_FIELDS:
            value = getattr(test_case, name, None)
            if value not in (None, "", []):
                result[name] = _clip(_jsonable(value))
        return result

    def _list_spans(self, test_case: LLMTestCase) -> List[Dict[str, Any]]:
        return [
            {
                "id": span_id,
                "depth": depth,
                "name": span.get("name"),
                "type": span.get("type"),
            }
            for span_id, depth, span in _walk_spans(test_case._trace_dict)
        ]

    def _read_span(
        self, test_case: LLMTestCase, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        wanted = str(args.get("id"))
        for span_id, _, span in _walk_spans(test_case._trace_dict):
            if span_id == wanted:
                body = {k: v for k, v in span.items() if k != "children"}
                return _clip(_jsonable(body))
        return {"error": f"No span with id {wanted!r}; call list_spans."}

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
        if fits and target is not EvaluatorTarget.MULTI_TURN:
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

        result: Dict[str, Any] = {}
        if _is_classifier(evaluator):
            result["label"] = evaluator.label
        else:
            result["score"] = evaluator.score
            result["success"] = evaluator.success
        result["reason"] = evaluator.reason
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
        native = self.using_native_model
        self.evaluation_cost = 0 if native else None
        self.input_tokens = 0 if native else None
        self.output_tokens = 0 if native else None
        return target

    def _verbose_logs(self, tools: List[JudgeTool], run: AgentJudgeRun) -> str:
        steps = []
        for i, step in enumerate(run.steps, start=1):
            if "verdict" in step:
                steps.append(f"{i}. verdict {step['verdict']}")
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
                f"Judging: {self.target.value if self.target else None}",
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


def _is_classifier(evaluator: Any) -> bool:
    from deepeval.classifiers.base_classifier import BaseClassifier

    return isinstance(evaluator, BaseClassifier)


def _quiet(method: Callable) -> Dict[str, Any]:
    """Keyword arguments that hide an evaluator's own progress indicator,
    when its measure method takes them."""
    params = inspect.signature(method).parameters
    return {"_show_indicator": False} if "_show_indicator" in params else {}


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


def _clip(value: Any) -> Any:
    """`value` with every long string cut to `_MAX_FIELD_CHARS`."""
    if isinstance(value, str) and len(value) > _MAX_FIELD_CHARS:
        cut = len(value) - _MAX_FIELD_CHARS
        return value[:_MAX_FIELD_CHARS] + f"… ({cut} more characters)"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value]
    return value


def _render(result: Any) -> str:
    text = json.dumps(result, default=str)
    if len(text) > _MAX_RESULT_CHARS:
        cut = len(text) - _MAX_RESULT_CHARS
        text = (
            text[:_MAX_RESULT_CHARS] + f"… (truncated, {cut} more characters)"
        )
    return text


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
    if annotation is str:

        def to_str(v):
            if v is None:
                raise ValueError("expected a string, got None")
            return str(v)

        return "str", to_str
    if annotation in (int, float):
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
        allow_none = type(None) in args
        options = [a for a in args if a is not type(None)]
        built = [_converter(a) for a in options]
        if any(b is None for b in built):
            return None
        if len(built) == 1:
            type_name, convert = built[0]
            if not allow_none:
                return type_name, convert

            def to_optional(v, _convert=convert):
                return None if v is None else _convert(v)

            return type_name, to_optional

        def to_union(v):
            if allow_none and v is None:
                return None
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
