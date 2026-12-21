from typing import Dict, List, Optional, Union, Tuple, Type
import asyncio
import itertools
import textwrap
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
    score_qag_verdicts,
    construct_verbose_logs,
    get_unit_interactions,
    get_turns_in_sliding_window,
    initialize_model,
    initialize_system_one_model,
    SystemOneEvalSpec,
    SystemOneVerdictSpec,
    parse_questions,
    run_system_one_eval,
    a_run_system_one_eval,
    split_sentences,
    generate_with_schema_and_extract,
    a_generate_with_schema_and_extract,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.turn_contextual_relevancy.schema import (
    ContextualRelevancyVerdict,
    ContextualRelevancyVerdicts,
    ContextualRelevancyScoreReason,
    InteractionContextualRelevancyScore,
)
from deepeval.templates import make_template_class
from deepeval.metrics.retrieval_context_display import (
    retrieval_context_to_strings,
)


def _contextual_relevancy_verdict_kwargs(multimodal: bool) -> Dict[str, str]:
    context_type = "context (image or string)" if multimodal else "context"
    statement_or_image = "statement or image" if multimodal else "statement"
    if multimodal:
        extraction_instructions = textwrap.dedent(
            """
            If the context is textual, you should first extract the statements found in the context if the context, which are high level information found in the context, before deciding on a verdict and optionally a reason for each statement.
            If the context is an image, `statement` should be a description of the image. Do not assume any information not visibly available.
            """
        ).strip()
        empty_context_instruction = ""
    else:
        extraction_instructions = (
            "You should first extract statements found in the context, which are "
            "high level information found in the context, before deciding on a "
            "verdict and optionally a reason for each statement."
        )
        empty_context_instruction = (
            "\nIf provided context contains no actual content or statements then: "
            'give "no" as a "verdict",\nput context into "statement", and '
            '"No statements found in provided context." into "reason".'
        )
    return {
        "context_type": context_type,
        "statement_or_image": statement_or_image,
        "extraction_instructions": extraction_instructions,
        "empty_context_instruction": empty_context_instruction,
    }


TurnContextualRelevancyTemplate = make_template_class(
    "TurnContextualRelevancyMetric"
)


class TurnContextualRelevancyMetric(BaseConversationalMetric):
    _required_test_case_params: List[MultiTurnParams] = [
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
        MultiTurnParams.RETRIEVAL_CONTEXT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of statements in the `retrieval_context` that are relevant to the user message of each interaction in `turns`, averaged over the conversation.",
        use_when=[
            "You want to know how much of what a RAG chatbot retrieved was relevant to what the user asked.",
            "You have no `expected_outcome` to compare the retrieval against.",
        ],
        avoid_when=[
            "You are evaluating a single input and output; use contextual_relevancy.",
            "You are judging whether the assistant's replies stick to the retrieved text; use turn_faithfulness.",
        ],
        systems=[EvaluatorSystem.RAG],
        concern=EvaluatorConcern.RETRIEVAL,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means everything retrieved was relevant to the user's messages; 0 means nothing retrieved was relevant.",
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
            TurnContextualRelevancyTemplate
        ] = TurnContextualRelevancyTemplate,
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
                        self._get_contextual_relevancy_scores(
                            window, multimodal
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
                    await self._a_get_contextual_relevancy_scores(
                        window, multimodal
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

    async def _a_get_contextual_relevancy_scores(
        self, turns_window: List[Turn], multimodal: bool
    ):
        windows_scores = []

        user_content = ""
        retrieval_context = []
        for turn in turns_window:
            if turn.role == "user":
                user_content += f"\n{turn.content} "
            else:
                if turn.retrieval_context is not None:
                    retrieval_context.extend(
                        retrieval_context_to_strings(turn.retrieval_context)
                    )

        verdicts = await self._a_generate_verdicts(
            user_content, retrieval_context, multimodal
        )
        score, reason = await self._a_get_interaction_score_and_reason(
            user_content,
            verdicts,
            multimodal,
            retrieval_context_count=len(retrieval_context),
        )
        interaction_score = InteractionContextualRelevancyScore(
            score=score,
            reason=reason,
            verdicts=verdicts,
        )

        windows_scores.append(interaction_score)

        return windows_scores

    def _get_contextual_relevancy_scores(
        self, turns_window: List[Turn], multimodal: bool
    ):
        windows_scores = []

        user_content = ""
        retrieval_context = []
        for turn in turns_window:
            if turn.role == "user":
                user_content += f"\n{turn.content} "
            else:
                if turn.retrieval_context is not None:
                    retrieval_context.extend(
                        retrieval_context_to_strings(turn.retrieval_context)
                    )

        verdicts = self._generate_verdicts(
            user_content, retrieval_context, multimodal
        )
        score, reason = self._get_interaction_score_and_reason(
            user_content,
            verdicts,
            multimodal,
            retrieval_context_count=len(retrieval_context),
        )
        interaction_score = InteractionContextualRelevancyScore(
            score=score,
            reason=reason,
            verdicts=verdicts,
        )
        windows_scores.append(interaction_score)

        return windows_scores

    async def _a_generate_verdicts(
        self, input: str, retrieval_context: List[str], multimodal: bool
    ) -> List[ContextualRelevancyVerdict]:
        if len(retrieval_context) == 0:
            return []

        verdicts: List[ContextualRelevancyVerdict] = []

        # Generate verdicts for each context node
        for context in retrieval_context:
            prompt = self._get_prompt(
                "generate_verdicts",
                input=input,
                context=context,
                multimodal=multimodal,
                **_contextual_relevancy_verdict_kwargs(multimodal),
            )

            result = await a_generate_qag_verdicts(
                metric=self,
                prompt=prompt,
                verdict_cls=ContextualRelevancyVerdict,
                verdicts_cls=ContextualRelevancyVerdicts,
                allowed=YES_NO,
                system_one=self._experimental_system_one_spec(
                    input, context, multimodal
                ),
            )

            verdicts.extend(result)

        return verdicts

    def _generate_verdicts(
        self, input: str, retrieval_context: List[str], multimodal: bool
    ) -> List[ContextualRelevancyVerdict]:
        if len(retrieval_context) == 0:
            return []

        verdicts: List[ContextualRelevancyVerdict] = []

        # Generate verdicts for each context node
        for context in retrieval_context:
            prompt = self._get_prompt(
                "generate_verdicts",
                input=input,
                context=context,
                multimodal=multimodal,
                **_contextual_relevancy_verdict_kwargs(multimodal),
            )

            result = generate_qag_verdicts(
                metric=self,
                prompt=prompt,
                verdict_cls=ContextualRelevancyVerdict,
                verdicts_cls=ContextualRelevancyVerdicts,
                allowed=YES_NO,
                system_one=self._experimental_system_one_spec(
                    input, context, multimodal
                ),
            )

            verdicts.extend(result)

        return verdicts

    def _experimental_system_one_spec(
        self, input: str, context: str, multimodal: bool
    ) -> Optional[SystemOneVerdictSpec]:
        if multimodal:
            return None
        return SystemOneVerdictSpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            items=split_sentences(context),
            item_key="statement",
            state={"user_message": input},
            build_verdict=lambda statement, verdict, p: (
                ContextualRelevancyVerdict(
                    statement=statement,
                    verdict=verdict,
                    reason=f"P(yes)={p:.2f}",
                )
            ),
        )

    def _system_one_eval_spec(
        self, test_case: ConversationalTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole conversation as one Jev request,
        each turn carrying its `role`, `content` and `retrieval_context`;
        see EXPERIMENTAL.md."""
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
            return "There were no retrieval contexts in the given turns to evaluate the contextual relevancy."
        # The contexts exist but the judge returned no verdicts for them, so
        # say that instead of reporting that there were none (#3629).
        return (
            "The evaluation model returned no verdicts for the "
            f"{retrieval_context_count} retrieval context(s) in the given "
            "turns, so the contextual relevancy could not be evaluated."
        )

    async def _a_get_interaction_score_and_reason(
        self,
        input: str,
        verdicts: List[ContextualRelevancyVerdict],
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
        verdicts: List[ContextualRelevancyVerdict],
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
        self, verdicts: List[ContextualRelevancyVerdict]
    ) -> float:
        return score_qag_verdicts(self, verdicts, passing=(Verdict.YES,))

    async def _a_get_interaction_reason(
        self,
        input: str,
        score: float,
        verdicts: List[ContextualRelevancyVerdict],
        multimodal: bool,
    ) -> str:
        if self.include_reason is False:
            return None

        # Separate relevant and irrelevant statements
        irrelevant_statements = []
        relevant_statements = []

        for verdict in verdicts:
            if verdict.verdict == Verdict.YES:
                relevant_statements.append(verdict.statement)
            else:
                irrelevant_statements.append(
                    f"{verdict.statement}: {verdict.reason}"
                )

        prompt = self._get_prompt(
            "generate_reason",
            input=input,
            irrelevant_statements=irrelevant_statements,
            relevant_statements=relevant_statements,
            score=format(score, ".2f"),
            multimodal=multimodal,
        )

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ContextualRelevancyScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _get_interaction_reason(
        self,
        input: str,
        score: float,
        verdicts: List[ContextualRelevancyVerdict],
        multimodal: bool,
    ) -> str:
        if self.include_reason is False:
            return None

        # Separate relevant and irrelevant statements
        irrelevant_statements = []
        relevant_statements = []

        for verdict in verdicts:
            if verdict.verdict == Verdict.YES:
                relevant_statements.append(verdict.statement)
            else:
                # Include the reason for irrelevance
                irrelevant_statements.append(
                    f"{verdict.statement}: {verdict.reason}"
                )

        prompt = self._get_prompt(
            "generate_reason",
            input=input,
            irrelevant_statements=irrelevant_statements,
            relevant_statements=relevant_statements,
            score=format(score, ".2f"),
            multimodal=multimodal,
        )

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=ContextualRelevancyScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _get_verbose_steps(
        self, windows_scores: List[InteractionContextualRelevancyScore]
    ):
        steps = []
        for index, interaction_score in enumerate(windows_scores):
            interaction_steps = [
                f"Window {index + 1} \n",
                f"Verdicts: {prettify_list(interaction_score.verdicts)} \n",
                f"Score: {interaction_score.score} \n",
                f"Reason: {interaction_score.reason} \n",
            ]
            steps.extend(interaction_steps)
        return steps

    def _generate_reason(
        self, scores: List[InteractionContextualRelevancyScore]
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
            schema_cls=ContextualRelevancyScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    async def _a_generate_reason(
        self, scores: List[InteractionContextualRelevancyScore]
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
            schema_cls=ContextualRelevancyScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _calculate_score(
        self, scores: List[InteractionContextualRelevancyScore]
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
        return "Turn Contextual Relevancy"
