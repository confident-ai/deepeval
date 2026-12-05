from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from dataclasses import dataclass, field
from pydantic import create_model

from deepeval.metrics.base_metric import (
    BaseConversationalMetric,
    PromptMixin,
)
from deepeval.metrics.conversational_g_eval.conversational_g_eval import (
    ConversationalGEval,
)
from deepeval.metrics.g_eval.utils import CONVERSATIONAL_G_EVAL_PARAMS
from deepeval.metrics.utils import (
    copy_metrics,
    initialize_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
    generate_binary_judgement,
    a_generate_binary_judgement,
    generate_choice_judgement,
    a_generate_choice_judgement,
    SystemOneBinarySpec,
    SystemOneChoiceSpec,
)
from deepeval.test_case import (
    ConversationalTestCase,
    MultiTurnParams,
    ToolCall,
    Turn,
)
from deepeval.utils import prettify_list

from deepeval.metrics.dag.schema import (
    BinaryJudgementVerdict,
    MetricScoreReason,
    TaskNodeOutput,
)


class ConversationalBaseNode(PromptMixin):
    def _validate(self) -> None:
        pass

    def _resolve_text(
        self,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
        sep: str = "\n\n",
    ) -> str:
        text = ""
        if parents is not None:
            for parent in parents:
                if isinstance(parent, ConversationalTaskNode):
                    text += f"{parent.output_label}:\n{outputs[parent]}{sep}"
        if self.evaluation_params is not None:
            if self.turn_window is not None:
                is_valid_turn_window(self.turn_window, test_case.turns)
                start, end = self.turn_window
            else:
                start, end = 0, len(test_case.turns) - 1
            turn_params = [
                param
                for param in self.evaluation_params
                if param.value in Turn.model_fields
            ]
            text += "Full Conversation: \n"
            for index in range(start, end + 1):
                turn = test_case.turns[index]
                for param in turn_params:
                    value = getattr(turn, param.value)
                    if isinstance(value, ToolCall):
                        value = repr(value)
                    text += f"{CONVERSATIONAL_G_EVAL_PARAMS[param]}:\n{value}\n"
                    text += "\n"
            for param in self.evaluation_params:
                if param in turn_params:
                    continue
                value = getattr(test_case, param.value)
                text += f"{CONVERSATIONAL_G_EVAL_PARAMS[param]}:\n{value}\n\n"
        return text


@dataclass
class ConversationalVerdictNode(ConversationalBaseNode):
    verdict: Union[str, bool]
    score: Optional[int] = None
    child: Optional[
        Union[
            ConversationalBaseNode,
            ConversationalGEval,
            BaseConversationalMetric,
        ]
    ] = None

    def __hash__(self):
        return id(self)

    def __post_init__(self):
        if self.score is not None and self.child is not None:
            raise ValueError(
                "A ConversationalVerdictNode can have either a 'score' or a 'child', but not both."
            )
        if self.score is None and self.child is None:
            raise ValueError(
                "A ConversationalVerdictNode must have either a 'score' or a 'child'."
            )
        if self.score is not None and not (0 <= self.score <= 10):
            raise ValueError("The score must be between 0 and 10, inclusive.")

    def _generate_reason(self, metric: BaseConversationalMetric) -> str:
        prompt = self._get_prompt(
            "generate_reason",
            template_class="VerdictNode",
            verbose_steps=metric._verbose_steps,
            score=metric.score,
            name=metric.__name__,
        )
        return generate_with_schema_and_extract(
            metric=metric,
            prompt=prompt,
            schema_cls=MetricScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_reason(self, metric: BaseConversationalMetric) -> str:
        prompt = self._get_prompt(
            "generate_reason",
            template_class="VerdictNode",
            verbose_steps=metric._verbose_steps,
            score=metric.score,
            name=metric.__name__,
        )
        return await a_generate_with_schema_and_extract(
            metric=metric,
            prompt=prompt,
            schema_cls=MetricScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _build_child_metric(self, metric: BaseConversationalMetric):
        copied = copy_metrics([self.child])[0]
        copied.verbose_mode = False
        if isinstance(copied, ConversationalGEval):
            # A ConversationalGEval leaf usually carries no 'model' of its
            # own, so the DAG's judge drives it. Override the judge on the
            # copy instead of rebuilding the metric from a subset of its
            # arguments, which dropped 'rubric', 'strict_mode',
            # 'top_logprobs', 'evaluation_template', 'async_mode', 'flaky'
            # and '_include_g_eval_suffix'.
            # Use the child's explicit model if set; otherwise fall back to
            # the DAG's judge model. Previously the child's model was always
            # overridden, ignoring user-supplied models on leaf metrics.
            if getattr(self.child, '_user_provided_model', False):
                copied.model = self.child.model
                copied.using_native_model = self.child.using_native_model
            else:
                copied.model, copied.using_native_model = initialize_model(
                    metric.model
                )
            copied.evaluation_model = copied.model.get_model_name()
        return copied

    def _run_child_metric(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
    ):
        copied = self._build_child_metric(metric)
        copied.measure(
            test_case=test_case,
            _show_indicator=False,
        )
        return copied

    async def _a_run_child_metric(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
    ):
        copied = self._build_child_metric(metric)
        await copied.a_measure(
            test_case=test_case,
            _show_indicator=False,
        )
        return copied


@dataclass
class ConversationalTaskNode(ConversationalBaseNode):
    instructions: str
    output_label: str
    children: List[ConversationalBaseNode] = field(default_factory=list)
    evaluation_params: Optional[List[MultiTurnParams]] = None
    turn_window: Optional[Tuple[int, int]] = None
    label: Optional[str] = None

    def __hash__(self):
        return id(self)

    def __post_init__(self):
        if self.children:
            from deepeval.metrics.dag.utils import warn_bottom_up_deprecation

            warn_bottom_up_deprecation("ConversationalTaskNode", "add_node")
            self._validate()

    def add_node(self, child: ConversationalBaseNode) -> ConversationalBaseNode:
        self.children.append(child)
        return child

    def _validate(self) -> None:
        for child in self.children:
            if not isinstance(child, ConversationalBaseNode):
                raise TypeError(
                    "A ConversationalTaskNode's children must be ConversationalBaseNode instances."
                )
            if isinstance(child, ConversationalVerdictNode):
                raise ValueError(
                    "A ConversationalTaskNode must not have a ConversationalVerdictNode as one of their 'children'."
                )

    def _execute(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
    ) -> Any:
        if self.evaluation_params is None and parents is None:
            raise ValueError(
                "A ConversationalTaskNode must have either a 'evaluation_params' or parent node(s)."
            )
        prompt = self._get_prompt(
            "generate_task_output",
            template_class="TaskNode",
            instructions=self.instructions,
            text=self._resolve_text(test_case, parents, outputs),
        )
        return generate_with_schema_and_extract(
            metric=metric,
            prompt=prompt,
            schema_cls=TaskNodeOutput,
            extract_schema=lambda s: s.output,
            extract_json=lambda data: data["output"],
        )

    async def _a_execute(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
    ) -> Any:
        if self.evaluation_params is None and parents is None:
            raise ValueError(
                "A ConversationalTaskNode must have either a 'evaluation_params' or parent node(s)."
            )
        prompt = self._get_prompt(
            "generate_task_output",
            template_class="TaskNode",
            instructions=self.instructions,
            text=self._resolve_text(test_case, parents, outputs),
        )
        return await a_generate_with_schema_and_extract(
            metric=metric,
            prompt=prompt,
            schema_cls=TaskNodeOutput,
            extract_schema=lambda s: s.output,
            extract_json=lambda data: data["output"],
        )


@dataclass
class ConversationalBinaryJudgementNode(ConversationalBaseNode):
    criteria: str
    children: List[ConversationalVerdictNode] = field(default_factory=list)
    evaluation_params: Optional[List[MultiTurnParams]] = None
    turn_window: Optional[Tuple[int, int]] = None
    label: Optional[str] = None

    def __hash__(self):
        return id(self)

    def __post_init__(self):
        if self.children:
            from deepeval.metrics.dag.utils import warn_bottom_up_deprecation

            warn_bottom_up_deprecation(
                "ConversationalBinaryJudgementNode", "add_verdict"
            )
            self._validate()

    def add_verdict(
        self,
        verdict: bool,
        *,
        score: Optional[int] = None,
        then: Optional[
            Union[
                ConversationalBaseNode,
                ConversationalGEval,
                BaseConversationalMetric,
            ]
        ] = None,
    ) -> ConversationalVerdictNode:
        node = ConversationalVerdictNode(
            verdict=verdict, score=score, child=then
        )
        self.children.append(node)
        return node

    def _validate(self) -> None:
        if len(self.children) != 2:
            raise ValueError(
                "ConversationalBinaryJudgementNode must have exactly 2 children."
            )
        for child in self.children:
            if not isinstance(child, ConversationalVerdictNode):
                raise TypeError(
                    "All children of ConversationalBinaryJudgementNode must be of type ConversationalVerdictNode."
                )
            if not isinstance(child.verdict, bool):
                raise ValueError(
                    "All children of ConversationalBinaryJudgementNode must have a boolean verdict."
                )
        verdicts = [child.verdict for child in self.children]
        if verdicts.count(True) != 1 or verdicts.count(False) != 1:
            raise ValueError(
                "ConversationalBinaryJudgementNode must have one True and one False ConversationalVerdictNode child."
            )

    def _execute(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
    ) -> BinaryJudgementVerdict:
        text = self._resolve_text(test_case, parents, outputs)
        prompt = self._get_prompt(
            "generate_binary_verdict",
            template_class="BinaryJudgement",
            criteria=self.criteria,
            text=text,
        )
        return generate_binary_judgement(
            metric=metric,
            prompt=prompt,
            schema_cls=BinaryJudgementVerdict,
            system_one=self._experimental_system_one_spec(text),
        )

    async def _a_execute(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
    ) -> BinaryJudgementVerdict:
        text = self._resolve_text(test_case, parents, outputs)
        prompt = self._get_prompt(
            "generate_binary_verdict",
            template_class="BinaryJudgement",
            criteria=self.criteria,
            text=text,
        )
        return await a_generate_binary_judgement(
            metric=metric,
            prompt=prompt,
            schema_cls=BinaryJudgementVerdict,
            system_one=self._experimental_system_one_spec(text),
        )

    def _experimental_system_one_spec(self, text: str) -> SystemOneBinarySpec:
        return SystemOneBinarySpec(
            instructions=self.criteria, state={"text": text}
        )


@dataclass
class ConversationalNonBinaryJudgementNode(ConversationalBaseNode):
    criteria: str
    children: List[ConversationalVerdictNode] = field(default_factory=list)
    evaluation_params: Optional[List[MultiTurnParams]] = None
    turn_window: Optional[Tuple[int, int]] = None
    label: Optional[str] = None

    def __hash__(self):
        return id(self)

    def __post_init__(self):
        if self.children:
            from deepeval.metrics.dag.utils import warn_bottom_up_deprecation

            warn_bottom_up_deprecation(
                "ConversationalNonBinaryJudgementNode", "add_verdict"
            )
            self._validate()

    def add_verdict(
        self,
        verdict: str,
        *,
        score: Optional[int] = None,
        then: Optional[
            Union[
                ConversationalBaseNode,
                ConversationalGEval,
                BaseConversationalMetric,
            ]
        ] = None,
    ) -> ConversationalVerdictNode:
        node = ConversationalVerdictNode(
            verdict=verdict, score=score, child=then
        )
        self.children.append(node)
        return node

    def _validate(self) -> None:
        if not self.children:
            raise ValueError(
                "ConversationalNonBinaryJudgementNode must have at least one child."
            )
        verdicts_set = set()
        for child in self.children:
            if not isinstance(child, ConversationalVerdictNode):
                raise TypeError(
                    "All children must be of type ConversationalVerdictNode."
                )
            if not isinstance(child.verdict, str):
                raise ValueError(
                    "The verdict attribute of all children must be a string."
                )
            if child.verdict in verdicts_set:
                raise ValueError(
                    f"Duplicate verdict found: {child.verdict} in children of ConversationalNonBinaryJudgementNode."
                )
            verdicts_set.add(child.verdict)

        self._verdict_options = list(verdicts_set)
        self._verdict_schema = create_model(
            "NonBinaryJudgementVerdict",
            verdict=(Literal[tuple(self._verdict_options)], ...),
            reason=(str, ...),
        )

    def _execute(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
    ) -> Any:
        text = self._resolve_text(test_case, parents, outputs)
        prompt = self._get_prompt(
            "generate_non_binary_verdict",
            template_class="NonBinaryJudgement",
            criteria=self.criteria,
            text=text,
            options=self._verdict_options,
        )
        return generate_choice_judgement(
            metric=metric,
            prompt=prompt,
            schema_cls=self._verdict_schema,
            options=self._verdict_options,
            system_one=self._experimental_system_one_spec(text),
        )

    async def _a_execute(
        self,
        metric: BaseConversationalMetric,
        test_case: ConversationalTestCase,
        parents: Optional[List[ConversationalBaseNode]],
        outputs: Dict[ConversationalBaseNode, Any],
    ) -> Any:
        text = self._resolve_text(test_case, parents, outputs)
        prompt = self._get_prompt(
            "generate_non_binary_verdict",
            template_class="NonBinaryJudgement",
            criteria=self.criteria,
            text=text,
            options=self._verdict_options,
        )
        return await a_generate_choice_judgement(
            metric=metric,
            prompt=prompt,
            schema_cls=self._verdict_schema,
            options=self._verdict_options,
            system_one=self._experimental_system_one_spec(text),
        )

    def _experimental_system_one_spec(self, text: str) -> SystemOneChoiceSpec:
        return SystemOneChoiceSpec(
            instructions=self.criteria,
            options=self._verdict_options,
            state={"text": text},
        )


def construct_node_verbose_log(
    node: ConversationalBaseNode,
    depth: int,
    node_metric: Optional[
        Union[ConversationalGEval, BaseConversationalMetric]
    ] = None,
    *,
    output: Optional[Any] = None,
    verdict: Optional[Any] = None,
) -> str:
    if isinstance(
        node,
        (
            ConversationalBinaryJudgementNode,
            ConversationalNonBinaryJudgementNode,
            ConversationalTaskNode,
        ),
    ):
        label = node.label if node.label else "None"

    if isinstance(
        node,
        (
            ConversationalBinaryJudgementNode,
            ConversationalNonBinaryJudgementNode,
        ),
    ):
        is_binary_node = isinstance(node, ConversationalBinaryJudgementNode)
        node_type = (
            "ConversationalBinaryJudgementNode"
            if is_binary_node
            else "ConversationalNonBinaryJudgementNode"
        )
        underscore_multiple = 34 if is_binary_node else 37
        star_multiple = 48 if is_binary_node else 53
        return (
            f"{'_' * underscore_multiple}\n"
            f"| {node_type} | Level == {depth} |\n"
            f"{'*' * star_multiple}\n"
            f"Label: {label}\n\n"
            "Criteria:\n"
            f"{node.criteria}\n\n"
            f"Verdict: {verdict.verdict}\n"
            f"Reason: {verdict.reason}\n"
        )
    elif isinstance(node, ConversationalTaskNode):
        return (
            "______________________________________________\n"
            f"| ConversationalTaskNode | Level == {depth} |\n"
            "**********************************************\n"
            f"Label: {label}\n\n"
            "Instructions:\n"
            f"{node.instructions}\n\n"
            f"{node.output_label}:\n{output}\n"
        )
    elif isinstance(node, ConversationalVerdictNode):
        type = None
        if node_metric:
            if isinstance(
                node_metric, (ConversationalGEval, BaseConversationalMetric)
            ):
                type = f"{node_metric.__name__} Metric"
        else:
            type = "Deterministic"

        verbose_log = (
            "_________________________________________________\n"
            f"| ConversationalVerdictNode | Level == {depth} |\n"
            "*************************************************\n"
            f"Verdict: {node.verdict}\n"
            f"Type: {type}"
        )
        if isinstance(node_metric, ConversationalGEval):
            verbose_log += f"\n\nCriteria:\n{node_metric.criteria}\n"
            verbose_log += f"Evaluation Steps:\n{prettify_list(node_metric.evaluation_steps)}"
        elif isinstance(node_metric, BaseConversationalMetric):
            verbose_log += f"\n\n{node_metric.verbose_logs}"

        return verbose_log


def is_valid_turn_window(
    turn_window: Tuple[int, int], turns: List[Turn]
) -> bool:
    if len(turn_window) != 2:
        raise ValueError(
            "A 'turn_window' must have only 2 indices representing start and end"
        )
    start, end = turn_window
    if (
        start > end
        or start == end
        or (end - start) >= len(turns)
        or start < 0
        or end < 0
        or end == len(turns)
    ):
        raise ValueError(
            "The 'turn_window' passed is invalid. Please recheck your 'turn_window' values."
        )
    return True
