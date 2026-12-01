from typing import Optional, List, Union, Type
import asyncio
from deepeval.utils import get_or_create_event_loop, prettify_list
from deepeval.metrics.utils import (
    prepare_measure,
    construct_verbose_logs,
    get_unit_interactions,
    initialize_model,
    initialize_system_one_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
    SystemOneEvalSpec,
    SystemOneScoreSpec,
    format_decision_reason,
    parse_questions,
    run_system_one_eval,
    a_run_system_one_eval,
    system_one_score,
    a_system_one_score,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.test_case import (
    ConversationalTestCase,
    MultiTurnParams,
    ToolCall,
    Turn,
)
from deepeval.metrics import BaseConversationalMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.tool_use.schema import (
    ToolSelectionScore,
    UserInputAndTools,
    ArgumentCorrectnessScore,
    Reason,
)
from deepeval.templates import make_template_class


ToolUseTemplate = make_template_class("ToolUseMetric")

TOOL_SELECTION_LEVELS = [
    "Irrelevant or unjustified",
    "Poor selection",
    "Mixed selection",
    "Mostly correct",
    "Perfectly matched",
]

ARGUMENT_CORRECTNESS_LEVELS = [
    "Nonsensical or unrelated",
    "Poor arguments",
    "Partially correct",
    "Mostly correct",
    "Fully correct",
]


class ToolUseMetric(BaseConversationalMetric):

    _required_test_case_params = [
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether an AI agent picked suitable tools from `available_tools` and passed correct arguments in the `tools_called` of each interaction in `turns`.",
        use_when=[
            "You want an AI agent's tool choices and arguments judged across a conversation without writing expected tools.",
            "You can supply the list of tools the agent had available.",
        ],
        avoid_when=[
            "You have `expected_tools` and want an exact comparison in code; use conversation_tool_correctness.",
            "You are evaluating a single input and output; use tool_correctness or argument_correctness.",
        ],
        systems=[EvaluatorSystem.AI_AGENT],
        concern=EvaluatorConcern.TOOL_USE,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        eval_mode_notes={
            EvaluatorEvalMode.SYSTEM_ONE: "A decision model judges the whole conversation in one request, and the score is the average of its tool selection and argument answers rather than the lower of the two. No LLM is called.",
        },
        score_meaning="The score is the lower of the tool selection score and the argument correctness score. 1 means the right tools were called with correct arguments throughout; 0 means the tool choices or the arguments were wrong.",
    )

    def __init__(
        self,
        available_tools: List[ToolCall],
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
        evaluation_template: Type[ToolUseTemplate] = ToolUseTemplate,
    ):
        self.available_tools = available_tools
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
                user_input_and_tools = self._get_user_input_and_turns(
                    unit_interactions
                )
                tool_selection_scores = [
                    self._get_tool_selection_score(
                        user_and_tools, multimodal=test_case.multimodal
                    )
                    for user_and_tools in user_input_and_tools
                ]
                argument_correctness_scores = [
                    self._get_argument_correctness_score(
                        user_and_tools, multimodal=test_case.multimodal
                    )
                    for user_and_tools in user_input_and_tools
                    if user_and_tools.tools_used
                ]
                self.score = self._calculate_score(
                    tool_selection_scores, argument_correctness_scores
                )
                tool_selection_reason = (
                    self._generate_reason_for_tool_selection(
                        tool_selection_scores, multimodal=test_case.multimodal
                    )
                )
                argument_correctness_reason = (
                    self._generate_reason_for_argument_correctness(
                        argument_correctness_scores,
                        multimodal=test_case.multimodal,
                    )
                )
                reasons = [
                    reason
                    for reason in (
                        tool_selection_reason,
                        argument_correctness_reason,
                    )
                    if reason
                ]
                self.reason = "\n".join(reasons) if reasons else None

                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Tool Selection Scores: {prettify_list(tool_selection_scores)} \n",
                        f"Argument Correctness Scores: {prettify_list(argument_correctness_scores)} \n",
                        f"Final Score: {self.score}",
                        f"Final Reason: {self.reason}",
                    ],
                )

                return self.score

    async def a_measure(
        self,
        test_case: ConversationalTestCase,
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

            unit_interactions = get_unit_interactions(test_case.turns)
            user_input_and_tools = self._get_user_input_and_turns(
                unit_interactions
            )
            tool_selection_scores = await asyncio.gather(
                *[
                    self._a_get_tool_selection_score(
                        user_and_tools, multimodal=test_case.multimodal
                    )
                    for user_and_tools in user_input_and_tools
                ]
            )
            argument_correctness_scores = await asyncio.gather(
                *[
                    self._a_get_argument_correctness_score(
                        user_and_tools, multimodal=test_case.multimodal
                    )
                    for user_and_tools in user_input_and_tools
                    if user_and_tools.tools_used
                ]
            )
            self.score = self._calculate_score(
                tool_selection_scores, argument_correctness_scores
            )
            tool_selection_reason = (
                await self._a_generate_reason_for_tool_selection(
                    tool_selection_scores, multimodal=test_case.multimodal
                )
            )
            argument_correctness_reason = (
                await self._a_generate_reason_for_argument_correctness(
                    argument_correctness_scores,
                    multimodal=test_case.multimodal,
                )
            )
            reasons = [
                reason
                for reason in (
                    tool_selection_reason,
                    argument_correctness_reason,
                )
                if reason
            ]
            self.reason = "\n".join(reasons) if reasons else None

            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Tool Selection Scores: {prettify_list(tool_selection_scores)} \n",
                    f"Argument Correctness Scores: {prettify_list(argument_correctness_scores)} \n",
                    f"Final Score: {self.score}",
                    f"Final Reason: {self.reason}",
                ],
            )

            return self.score

    def _get_argument_correctness_score(
        self, user_and_tools: UserInputAndTools, *, multimodal: bool
    ):
        value = system_one_score(
            self,
            self._system_one_score_spec(
                "argument_correctness", user_and_tools, multimodal
            ),
        )
        if value is not None:
            return ArgumentCorrectnessScore(
                score=value,
                reason=format_decision_reason(
                    self, "argument correctness", value
                ),
            )
        prompt = self._get_prompt(
            "get_argument_correctness_score",
            user_input=user_and_tools.user_messages,
            assistant_messages=user_and_tools.assistant_messages,
            tools_called=user_and_tools.tools_called,
            available_tools=user_and_tools.available_tools,
            multimodal=multimodal,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ArgumentCorrectnessScore,
            extract_schema=lambda s: s,
            extract_json=lambda data: ArgumentCorrectnessScore(**data),
        )

    async def _a_get_argument_correctness_score(
        self,
        user_and_tools: UserInputAndTools,
        *,
        multimodal: bool,
    ):
        value = await a_system_one_score(
            self,
            self._system_one_score_spec(
                "argument_correctness", user_and_tools, multimodal
            ),
        )
        if value is not None:
            return ArgumentCorrectnessScore(
                score=value,
                reason=format_decision_reason(
                    self, "argument correctness", value
                ),
            )
        prompt = self._get_prompt(
            "get_argument_correctness_score",
            user_input=user_and_tools.user_messages,
            assistant_messages=user_and_tools.assistant_messages,
            tools_called=user_and_tools.tools_called,
            available_tools=user_and_tools.available_tools,
            multimodal=multimodal,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ArgumentCorrectnessScore,
            extract_schema=lambda s: s,
            extract_json=lambda data: ArgumentCorrectnessScore(**data),
        )

    def _get_tool_selection_score(
        self,
        user_and_tools: UserInputAndTools,
        *,
        multimodal: bool,
    ):
        value = system_one_score(
            self,
            self._system_one_score_spec(
                "tool_selection", user_and_tools, multimodal
            ),
        )
        if value is not None:
            return ToolSelectionScore(
                score=value,
                reason=format_decision_reason(self, "tool selection", value),
            )
        prompt = self._get_prompt(
            "get_tool_selection_score",
            user_input=user_and_tools.user_messages,
            assistant_messages=user_and_tools.assistant_messages,
            tools_called=user_and_tools.tools_called,
            available_tools=user_and_tools.available_tools,
            multimodal=multimodal,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ToolSelectionScore,
            extract_schema=lambda s: s,
            extract_json=lambda data: ToolSelectionScore(**data),
        )

    async def _a_get_tool_selection_score(
        self,
        user_and_tools: UserInputAndTools,
        *,
        multimodal: bool,
    ):
        value = await a_system_one_score(
            self,
            self._system_one_score_spec(
                "tool_selection", user_and_tools, multimodal
            ),
        )
        if value is not None:
            return ToolSelectionScore(
                score=value,
                reason=format_decision_reason(self, "tool selection", value),
            )
        prompt = self._get_prompt(
            "get_tool_selection_score",
            user_input=user_and_tools.user_messages,
            assistant_messages=user_and_tools.assistant_messages,
            tools_called=user_and_tools.tools_called,
            available_tools=user_and_tools.available_tools,
            multimodal=multimodal,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ToolSelectionScore,
            extract_schema=lambda s: s,
            extract_json=lambda data: ToolSelectionScore(**data),
        )

    def _get_user_input_and_turns(
        self,
        unit_interactions: List[List[Turn]],
    ) -> List[UserInputAndTools]:
        user_inputs_and_tools = []
        available_tools = ",".join(
            [repr(tool) for tool in self.available_tools]
        )
        for unit_interaction in unit_interactions:
            if len(unit_interaction) < 2:
                continue
            user_messages = ""
            assistant_messages = ""
            tools_called = []
            tools_used = False
            for turn in unit_interaction:
                if turn.role == "user":
                    user_messages += f"{turn.content} \n"
                else:
                    break
            for turn in unit_interaction[1:]:
                if turn.role == "assistant":
                    assistant_messages += f"{turn.content} \n"
                    if turn.tools_called:
                        tools_called.extend(turn.tools_called)
                        tools_used = True
            tools_called = ",".join([repr(tool) for tool in tools_called])
            new_user_input_tools = UserInputAndTools(
                user_messages=user_messages,
                assistant_messages=assistant_messages,
                tools_called=tools_called,
                available_tools=available_tools,
                tools_used=tools_used,
            )
            user_inputs_and_tools.append(new_user_input_tools)
        return user_inputs_and_tools

    def _calculate_score(
        self,
        tool_use_scores: List[ToolSelectionScore],
        argument_correctness_scores: List[ArgumentCorrectnessScore],
    ):
        tools_scores_sum = sum(
            [tool_use_score.score for tool_use_score in tool_use_scores]
        )
        arguments_scores_sum = sum(
            [
                argument_correctness_score.score
                for argument_correctness_score in argument_correctness_scores
            ]
        )
        tool_selections_scores_divisor = (
            len(tool_use_scores) if len(tool_use_scores) > 0 else 1
        )
        argument_correctness_score_divisor = (
            len(argument_correctness_scores)
            if len(argument_correctness_scores) > 0
            else 1
        )
        tools_selction_score = tools_scores_sum / tool_selections_scores_divisor
        argument_correctness_score = (
            arguments_scores_sum / argument_correctness_score_divisor
        )
        score = min(tools_selction_score, argument_correctness_score)
        return 0 if self.strict_mode and score < self.threshold else score

    def _generate_reason_for_tool_selection(
        self,
        tool_use_scores: List[ToolSelectionScore],
        *,
        multimodal: bool,
    ):
        if self.include_reason is False:
            return None

        scores_and_reasons = ""
        for tool_use in tool_use_scores:
            scores_and_reasons += (
                f"\nScore: {tool_use.score} \nReason: {tool_use.reason} \n"
            )
        prompt = self._get_prompt(
            "get_tool_selection_final_reason",
            all_scores_and_reasons=scores_and_reasons,
            final_score=self.score,
            threshold=self.threshold,
            multimodal=multimodal,
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Reason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _generate_reason_for_argument_correctness(
        self,
        argument_correctness_scores: List[ArgumentCorrectnessScore],
        *,
        multimodal: bool,
    ):
        if self.include_reason is False:
            return None

        scores_and_reasons = ""
        for tool_use in argument_correctness_scores:
            scores_and_reasons += (
                f"\nScore: {tool_use.score} \nReason: {tool_use.reason} \n"
            )
        prompt = self._get_prompt(
            "get_tool_argument_final_reason",
            all_scores_and_reasons=scores_and_reasons,
            final_score=self.score,
            threshold=self.threshold,
            multimodal=multimodal,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Reason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_reason_for_tool_selection(
        self, tool_use_scores: List[ToolSelectionScore], *, multimodal: bool
    ):
        if self.include_reason is False:
            return None

        scores_and_reasons = ""
        for tool_use in tool_use_scores:
            scores_and_reasons += (
                f"\nScore: {tool_use.score} \nReason: {tool_use.reason} \n"
            )
        prompt = self._get_prompt(
            "get_tool_selection_final_reason",
            all_scores_and_reasons=scores_and_reasons,
            final_score=self.score,
            threshold=self.threshold,
            multimodal=multimodal,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Reason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_reason_for_argument_correctness(
        self,
        argument_correctness_scores: List[ArgumentCorrectnessScore],
        *,
        multimodal: bool,
    ):
        if self.include_reason is False:
            return None

        scores_and_reasons = ""
        for tool_use in argument_correctness_scores:
            scores_and_reasons += (
                f"\nScore: {tool_use.score} \nReason: {tool_use.reason} \n"
            )
        prompt = self._get_prompt(
            "get_tool_argument_final_reason",
            all_scores_and_reasons=scores_and_reasons,
            final_score=self.score,
            threshold=self.threshold,
            multimodal=multimodal,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Reason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _system_one_score_spec(
        self,
        kind: str,
        user_and_tools: UserInputAndTools,
        multimodal: bool,
    ) -> Optional[SystemOneScoreSpec]:
        if multimodal:
            return None
        return SystemOneScoreSpec(
            instructions=self._get_prompt(
                f"_experimental_system_one_{kind}_score"
            ),
            levels=(
                TOOL_SELECTION_LEVELS
                if kind == "tool_selection"
                else ARGUMENT_CORRECTNESS_LEVELS
            ),
            state={
                "user_messages": user_and_tools.user_messages,
                "assistant_messages": user_and_tools.assistant_messages,
                "tools_called": user_and_tools.tools_called,
                "available_tools": user_and_tools.available_tools,
            },
        )

    def _system_one_eval_spec(
        self, test_case: ConversationalTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole conversation as one Jev request,
        each turn carrying its `role`, `content` and `tools_called`, with the
        metric's `available_tools`; see EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=[
                MultiTurnParams.ROLE,
                MultiTurnParams.CONTENT,
                MultiTurnParams.TOOLS_CALLED,
            ],
            questions=parse_questions(
                self._get_prompt("_experimental_system_one_questions")
            ),
            extra_state={
                "available_tools": [
                    tool.model_dump(mode="json", exclude_none=True)
                    for tool in self.available_tools
                ],
            },
        )

    @property
    def __name__(self):
        return "Tool Use"
