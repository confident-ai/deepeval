from typing import List, Optional, Union, Tuple, Type
import asyncio
import itertools
from deepeval.test_case import ConversationalTestCase, MultiTurnParams, Turn
from deepeval.metrics import BaseConversationalMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.utils import (
    get_or_create_event_loop,
    prettify_list,
)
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
    construct_verbose_logs,
    get_unit_interactions,
    get_turns_in_sliding_window,
    initialize_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.retrieval_context_display import id_retrieval_context
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.test_case import MLLMImage
from deepeval.metrics.turn_contextual_precision.schema import (
    ContextualPrecisionVerdict,
    Verdicts,
    ContextualPrecisionScoreReason,
    InteractionContextualPrecisionScore,
)
from deepeval.templates import make_template_class


def _contextual_precision_verdict_fields(
    retrieval_context: List[str],
    multimodal: bool,
) -> Tuple[str, Union[List[str], List[Union[str, MLLMImage]]], str]:
    document_count_str = (
        f" ({len(retrieval_context)} document"
        f"{'s' if len(retrieval_context) > 1 else ''})"
    )
    context_to_display = (
        id_retrieval_context(retrieval_context)
        if multimodal
        else retrieval_context
    )
    multimodal_note = " (which can be text or an image)" if multimodal else ""
    return document_count_str, context_to_display, multimodal_note


TurnContextualPrecisionTemplate = make_template_class(
    "TurnContextualPrecisionMetric"
)


class TurnContextualPrecisionMetric(BaseConversationalMetric):
    _required_test_case_params: List[MultiTurnParams] = [
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
        MultiTurnParams.RETRIEVAL_CONTEXT,
        MultiTurnParams.EXPECTED_OUTCOME,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the `retrieval_context` nodes useful for reaching the `expected_outcome` are ranked above the irrelevant ones in each interaction in `turns`, averaged over the conversation.",
        use_when=[
            "You are tuning the reranker or ordering of a RAG chatbot's retriever across a conversation.",
            "Your test case has an `expected_outcome` and a `retrieval_context` on the assistant turns.",
        ],
        avoid_when=[
            "You are evaluating a single input and output; use contextual_precision.",
            "You have no `expected_outcome`; use turn_contextual_relevancy.",
        ],
        systems=[EvaluatorSystem.RAG],
        concern=EvaluatorConcern.RETRIEVAL,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means the relevant nodes were ranked above the irrelevant ones in every interaction; 0 means the relevant nodes were ranked last or none were retrieved.",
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
        flaky: bool = False,
        evaluation_template: Type[
            TurnContextualPrecisionTemplate
        ] = TurnContextualPrecisionTemplate,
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
        self.evaluation_template = evaluation_template

    def measure(
        self,
        test_case: ConversationalTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ):
        prepare_measure(self, test_case)
        multimodal = test_case.multimodal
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
                scores = []
                for window in turns_windows:
                    scores.extend(
                        self._get_contextual_precision_scores(
                            window, test_case.expected_outcome, multimodal
                        )
                    )
                self.score = self._calculate_score(scores)
                self.success = self.is_successful()
                self.reason = self._generate_reason(scores)
                verbose_steps = self._get_verbose_steps(scores)
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        *verbose_steps,
                        f"Final Score: {self.score}\n",
                        f"Final Reason: {self.reason}\n",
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
        multimodal = test_case.multimodal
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
            scores = []
            tasks = []

            async def get_individual_scores(window):
                scores.extend(
                    await self._a_get_contextual_precision_scores(
                        window, test_case.expected_outcome, multimodal
                    )
                )

            for window in turns_windows:
                tasks.append(get_individual_scores(window))
            await asyncio.gather(*tasks)
            self.score = self._calculate_score(scores)
            self.success = self.is_successful()
            self.reason = await self._a_generate_reason(scores)
            verbose_steps = self._get_verbose_steps(scores)
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    *verbose_steps,
                    f"Final Score: {self.score}\n",
                    f"Final Reason: {self.reason}\n",
                ],
            )

            return self.score

    async def _a_get_contextual_precision_scores(
        self,
        turns_window: List[Turn],
        expected_outcome: str,
        multimodal: bool,
    ):
        windows_scores = []

        user_content = ""
        retrieval_context = []
        for turn in turns_window:
            if turn.role == "user":
                user_content += f"\n{turn.content} "
            else:
                if turn.retrieval_context is not None:
                    retrieval_context.extend(turn.retrieval_context)

        verdicts = await self._a_generate_verdicts(
            user_content,
            expected_outcome,
            retrieval_context,
            multimodal,
        )
        score, reason = await self._a_get_interaction_score_and_reason(
            user_content,
            verdicts,
            multimodal,
            retrieval_context_count=len(retrieval_context),
        )
        interaction_score = InteractionContextualPrecisionScore(
            score=score,
            reason=reason,
            verdicts=verdicts,
        )
        windows_scores.append(interaction_score)

        return windows_scores

    def _get_contextual_precision_scores(
        self,
        turns_window: List[Turn],
        expected_outcome: str,
        multimodal: bool,
    ):
        windows_scores = []

        user_content = ""
        retrieval_context = []
        for turn in turns_window:
            if turn.role == "user":
                user_content += f"\n{turn.content} "
            else:
                if turn.retrieval_context is not None:
                    retrieval_context.extend(turn.retrieval_context)

        verdicts = self._generate_verdicts(
            user_content,
            expected_outcome,
            retrieval_context,
            multimodal,
        )
        score, reason = self._get_interaction_score_and_reason(
            user_content,
            verdicts,
            multimodal,
            retrieval_context_count=len(retrieval_context),
        )
        interaction_score = InteractionContextualPrecisionScore(
            score=score,
            reason=reason,
            verdicts=verdicts,
        )
        windows_scores.append(interaction_score)

        return windows_scores

    async def _a_generate_verdicts(
        self,
        input: str,
        expected_outcome: str,
        retrieval_context: List[str],
        multimodal: bool,
    ) -> List[ContextualPrecisionVerdict]:
        if len(retrieval_context) == 0:
            return []

        verdicts: List[ContextualPrecisionVerdict] = []

        doc_str, ctx_disp, mm_note = _contextual_precision_verdict_fields(
            retrieval_context, multimodal
        )
        prompt = self._get_prompt(
            "generate_verdicts",
            input=input,
            expected_outcome=expected_outcome,
            multimodal=multimodal,
            document_count_str=doc_str,
            context_to_display=ctx_disp,
            multimodal_note=mm_note,
        )

        return await a_generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=ContextualPrecisionVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(
                input, expected_outcome, retrieval_context
            ),
        )

    def _generate_verdicts(
        self,
        input: str,
        expected_outcome: str,
        retrieval_context: List[str],
        multimodal: bool,
    ) -> List[ContextualPrecisionVerdict]:
        if len(retrieval_context) == 0:
            return []

        verdicts: List[ContextualPrecisionVerdict] = []

        doc_str, ctx_disp, mm_note = _contextual_precision_verdict_fields(
            retrieval_context, multimodal
        )
        prompt = self._get_prompt(
            "generate_verdicts",
            input=input,
            expected_outcome=expected_outcome,
            multimodal=multimodal,
            document_count_str=doc_str,
            context_to_display=ctx_disp,
            multimodal_note=mm_note,
        )

        return generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=ContextualPrecisionVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO,
            system_one=self._experimental_system_one_spec(
                input, expected_outcome, retrieval_context
            ),
        )

    def _experimental_system_one_spec(
        self, input: str, expected_outcome: str, retrieval_context: List[str]
    ) -> SystemOneVerdictSpec:
        return SystemOneVerdictSpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            items=retrieval_context,
            item_key="node",
            state={"user_message": input, "assistant_output": expected_outcome},
        )

    def _system_one_eval_spec(
        self, test_case: ConversationalTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole conversation as one Jev request,
        each turn carrying its `role`, `content` and ordered
        `retrieval_context`, plus the `expected_outcome`; see
        EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=self._required_test_case_params,
            questions=parse_questions(
                self._get_prompt("_experimental_system_one_questions")
            ),
        )

    def _empty_verdicts_reason(self, retrieval_context_count: int) -> str:
        if retrieval_context_count == 0:
            return "There were no retrieval contexts in the given turns to evaluate the contextual precision."
        # The contexts exist but the judge returned no verdicts for them, so
        # say that instead of reporting that there were none (#3629).
        return (
            "The evaluation model returned no verdicts for the "
            f"{retrieval_context_count} retrieval context(s) in the given "
            "turns, so the contextual precision could not be evaluated."
        )

    async def _a_get_interaction_score_and_reason(
        self,
        input: str,
        verdicts: List[ContextualPrecisionVerdict],
        multimodal: bool,
        retrieval_context_count: int = 0,
    ) -> Tuple[float, str]:
        if len(verdicts) == 0:
            return 1, self._empty_verdicts_reason(retrieval_context_count)

        score = self._calculate_interaction_score(verdicts)
        reason = await self._a_get_interaction_reason(
            input, score, verdicts, multimodal
        )
        return (
            (0, reason)
            if self.strict_mode and score < self.threshold
            else (score, reason)
        )

    def _get_interaction_score_and_reason(
        self,
        input: str,
        verdicts: List[ContextualPrecisionVerdict],
        multimodal: bool,
        retrieval_context_count: int = 0,
    ) -> Tuple[float, str]:
        if len(verdicts) == 0:
            return 1, self._empty_verdicts_reason(retrieval_context_count)

        score = self._calculate_interaction_score(verdicts)
        reason = self._get_interaction_reason(
            input, score, verdicts, multimodal
        )
        return (
            (0, reason)
            if self.strict_mode and score < self.threshold
            else (score, reason)
        )

    def _calculate_interaction_score(
        self, verdicts: List[ContextualPrecisionVerdict]
    ) -> float:
        number_of_verdicts = len(verdicts)
        if number_of_verdicts == 0:
            return 0

        # Convert verdicts to binary list where 'yes' is 1 and others are 0
        node_verdicts = [1 if v.verdict == Verdict.YES else 0 for v in verdicts]

        sum_weighted_precision_at_k = 0.0
        relevant_nodes_count = 0

        for k, is_relevant in enumerate(node_verdicts, start=1):
            # If the item is relevant, update the counter and add weighted precision to sum
            if is_relevant:
                relevant_nodes_count += 1
                precision_at_k = relevant_nodes_count / k
                sum_weighted_precision_at_k += precision_at_k * is_relevant

        if relevant_nodes_count == 0:
            return 0

        score = sum_weighted_precision_at_k / relevant_nodes_count
        return 0 if self.strict_mode and score < self.threshold else score

    async def _a_get_interaction_reason(
        self,
        input: str,
        score: float,
        verdicts: List[ContextualPrecisionVerdict],
        multimodal: bool,
    ) -> str:
        if self.include_reason is False:
            return None

        # Prepare verdicts with node information for reasoning
        verdicts_with_nodes = []
        for i, verdict in enumerate(verdicts):
            verdicts_with_nodes.append(
                {
                    "verdict": verdict.verdict,
                    "reason": verdict.reason,
                    "node": f"Node {i + 1}",
                }
            )

        prompt = self._get_prompt(
            "generate_reason",
            input=input,
            score=format(score, ".2f"),
            verdicts=verdicts_with_nodes,
            multimodal=multimodal,
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ContextualPrecisionScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _get_interaction_reason(
        self,
        input: str,
        score: float,
        verdicts: List[ContextualPrecisionVerdict],
        multimodal: bool,
    ) -> str:
        if self.include_reason is False:
            return None

        # Prepare verdicts with node information for reasoning
        verdicts_with_nodes = []
        for i, verdict in enumerate(verdicts):
            verdicts_with_nodes.append(
                {
                    "verdict": verdict.verdict,
                    "reason": verdict.reason,
                    "node": f"Node {i + 1}",
                }
            )

        prompt = self._get_prompt(
            "generate_reason",
            input=input,
            score=format(score, ".2f"),
            verdicts=verdicts_with_nodes,
            multimodal=multimodal,
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ContextualPrecisionScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _get_verbose_steps(
        self, interaction_scores: List[InteractionContextualPrecisionScore]
    ):
        steps = []
        for index, interaction_score in enumerate(interaction_scores):
            interaction_steps = [
                f"Window {index + 1} \n",
                f"Verdicts: {prettify_list(interaction_score.verdicts)} \n",
                f"Score: {interaction_score.score} \n",
                f"Reason: {interaction_score.reason} \n",
            ]
            steps.extend(interaction_steps)
        return steps

    def _generate_reason(
        self, scores: List[InteractionContextualPrecisionScore]
    ) -> str:
        if self.include_reason is False:
            return None

        if len(scores) == 0:
            return "There were no retrieval contexts in your turns to evaluate, hence the score is 1"

        reasons = []
        for score in scores:
            reasons.append(score.reason)

        prompt = self._get_prompt(
            "generate_final_reason",
            final_score=self.score,
            success=self.success,
            reasons=reasons,
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ContextualPrecisionScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_reason(
        self, scores: List[InteractionContextualPrecisionScore]
    ) -> str:
        if self.include_reason is False:
            return None

        if len(scores) == 0:
            return "There were no retrieval contexts in your turns to evaluate, hence the score is 1"

        reasons = []
        for score in scores:
            reasons.append(score.reason)

        prompt = self._get_prompt(
            "generate_final_reason",
            final_score=self.score,
            success=self.success,
            reasons=reasons,
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ContextualPrecisionScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _calculate_score(
        self, scores: List[InteractionContextualPrecisionScore]
    ) -> float:
        number_of_scores = len(scores)
        if number_of_scores == 0:
            return 1
        total_score = 0
        for score in scores:
            total_score += score.score
        score = total_score / number_of_scores
        return 0 if self.strict_mode and score < self.threshold else score

    @property
    def __name__(self):
        return "Turn Contextual Precision"
