from typing import List, Optional, Union, Type
import asyncio

from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.test_case import (
    LLMTestCase,
    SingleTurnParams,
)
from deepeval.metrics import BaseMetric
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.faithfulness.faithfulness import (
    _faithfulness_claims_multimodal_instruction,
    _faithfulness_truths_limit_phrase,
    _faithfulness_truths_multimodal_instruction,
)
from deepeval.utils import get_or_create_event_loop, prettify_list
from deepeval.metrics.base_metric import Verdict, YES_NO, YES_NO_BORDERLINE
from deepeval.metrics.utils import (
    normalize_qag_verdict,
    prepare_measure,
    generate_qag_verdicts,
    a_generate_qag_verdicts,
    SystemOneEvalSpec,
    SystemOneVerdictSpec,
    initialize_system_one_model,
    parse_questions,
    run_system_one_eval,
    a_run_system_one_eval,
    score_qag_verdicts,
    construct_verbose_logs,
    initialize_model,
    a_generate_with_schema_and_extract,
    generate_with_schema_and_extract,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.summarization.schema import (
    ScoreType,
    SummarizationAlignmentVerdict,
    SummarizationCoverageVerdict,
    Verdicts,
    Questions,
    Answers,
    SummarizationScoreReason,
)
from deepeval.metrics.faithfulness.schema import Truths, Claims
from deepeval.templates import make_template_class


SummarizationTemplate = make_template_class("SummarizationMetric")


def _coverage_answer(raw: Optional[str]) -> Optional[Verdict]:
    """A coverage answer ("yes" / "no") as a ``Verdict``, or ``None``.

    Uses the shared QAG normalizer, so "Yes." or "yes, it does" count the same
    as "yes" instead of silently counting as a non-answer. Anything outside
    yes/no (for example "Not mentioned") becomes ``None``.
    """
    return normalize_qag_verdict(raw, YES_NO)


class SummarizationMetric(BaseMetric):

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures the quality of a summary (actual_output) of the original text (input), as the lower of an alignment score (share of summary claims the original supports) and a coverage score (share of yes/no questions about the original that the summary answers the same way).",
        use_when=[
            "Evaluating a summarisation feature where the input is the full text to summarise.",
            "You need to catch both invented details and missing key information in a summary.",
        ],
        avoid_when=[
            "The output is an answer rather than a summary of the input; use hallucination or faithfulness.",
            "You only care whether a response addresses the input; use answer_relevancy.",
        ],
        concern=EvaluatorConcern.CORRECTNESS,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
            EvaluatorEvalMode.SYSTEM_ONE,
        ],
        score_meaning="1 means every claim in the summary is supported by the original text and the summary covers all the assessed information; 0 means the summary is entirely unsupported or covers none of it.",
    )

    def __init__(
        self,
        threshold: Optional[float] = 0.5,
        n: int = 5,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        system_one_model: Optional[
            Union[str, DeepEvalBaseSystemOneModel]
        ] = None,
        eval_mode: Optional[EvalModeName] = None,
        assessment_questions: Optional[List[str]] = None,
        include_reason: bool = True,
        async_mode=True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        truths_extraction_limit: Optional[int] = None,
        flaky: bool = False,
        evaluation_template: Type[
            SummarizationTemplate
        ] = SummarizationTemplate,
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

        if assessment_questions is not None and len(assessment_questions) == 0:
            self.assessment_questions = None
        else:
            self.assessment_questions = assessment_questions

        self.include_reason = include_reason
        self.n = n
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky

        self.truths_extraction_limit = truths_extraction_limit
        if self.truths_extraction_limit is not None:
            self.truths_extraction_limit = max(self.truths_extraction_limit, 0)
        self.evaluation_template = evaluation_template

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:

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

                self.truths: List[str] = self._generate_truths(test_case.input)
                self.claims: List[str] = self._generate_claims(
                    test_case.actual_output
                )
                self.coverage_verdicts: List[SummarizationCoverageVerdict] = (
                    self._generate_coverage_verdicts(test_case)
                )
                self.alignment_verdicts: List[SummarizationAlignmentVerdict] = (
                    self._generate_alignment_verdicts()
                )
                alignment_score = self._calculate_score(ScoreType.ALIGNMENT)
                coverage_score = self._calculate_score(ScoreType.COVERAGE)
                self.score_breakdown = {
                    ScoreType.ALIGNMENT.value: alignment_score,
                    ScoreType.COVERAGE.value: coverage_score,
                }
                self.score = min(alignment_score, coverage_score)
                self.reason = self._generate_reason()
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Truths (limit={self.truths_extraction_limit}):\n{prettify_list(self.truths)}",
                        f"Claims:\n{prettify_list(self.claims)}",
                        f"Assessment Questions:\n{prettify_list(self.assessment_questions)}",
                        f"Coverage Verdicts:\n{prettify_list(self.coverage_verdicts)}",
                        f"Alignment Verdicts:\n{prettify_list(self.alignment_verdicts)}",
                        f"Score: {self.score}\nReason: {self.reason}",
                    ],
                )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:

        prepare_measure(self, test_case)
        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            if await a_run_system_one_eval(self, test_case):
                return self.score

            self.truths, self.claims = await asyncio.gather(
                self._a_generate_truths(test_case.input),
                self._a_generate_claims(test_case.actual_output),
            )
            (
                self.coverage_verdicts,
                self.alignment_verdicts,
            ) = await asyncio.gather(
                self._a_generate_coverage_verdicts(test_case),
                self._a_generate_alignment_verdicts(),
            )
            alignment_score = self._calculate_score(ScoreType.ALIGNMENT)
            coverage_score = self._calculate_score(ScoreType.COVERAGE)
            self.score_breakdown = {
                ScoreType.ALIGNMENT.value: alignment_score,
                ScoreType.COVERAGE.value: coverage_score,
            }
            self.score = min(alignment_score, coverage_score)
            self.reason = await self._a_generate_reason()
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Truths (limit={self.truths_extraction_limit}):\n{prettify_list(self.truths)}",
                    f"Claims:\n{prettify_list(self.claims)}",
                    f"Assessment Questions:\n{prettify_list(self.assessment_questions)}",
                    f"Coverage Verdicts:\n{prettify_list(self.coverage_verdicts)}",
                    f"Alignment Verdicts:\n{prettify_list(self.alignment_verdicts)}",
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )

            return self.score

    async def _a_generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        contradictions = []
        redundancies = []
        for verdict in self.alignment_verdicts:
            if verdict.verdict == Verdict.NO:
                contradictions.append(verdict.reason)
            elif verdict.verdict == Verdict.BORDERLINE:
                redundancies.append(verdict.reason)

        questions = []
        if self.coverage_verdicts:
            for verdict in self.coverage_verdicts:
                # Same rule as the coverage score: a question the original
                # answers "yes" is missed unless the summary also answers "yes".
                if (
                    _coverage_answer(verdict.original_verdict) == Verdict.YES
                    and _coverage_answer(verdict.summary_verdict) != Verdict.YES
                ):
                    questions.append(verdict.question)

        prompt: dict = self._get_prompt(
            "generate_reason",
            contradictions=contradictions,
            redundancies=redundancies,
            questions=questions,
            score=format(self.score, ".2f"),
        )

        if len(questions) > 0:
            prompt += f"""Questions the original text can answer but not the summary:
{questions}

"""
        prompt += """JSON:
"""

        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=SummarizationScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _generate_reason(self) -> Optional[str]:
        if self.include_reason is False:
            return None

        contradictions = []
        redundancies = []
        for verdict in self.alignment_verdicts:
            if verdict.verdict == Verdict.NO:
                contradictions.append(verdict.reason)
            elif verdict.verdict == Verdict.BORDERLINE:
                redundancies.append(verdict.reason)

        questions = []
        if self.coverage_verdicts:
            for verdict in self.coverage_verdicts:
                # Same rule as the coverage score: a question the original
                # answers "yes" is missed unless the summary also answers "yes".
                if (
                    _coverage_answer(verdict.original_verdict) == Verdict.YES
                    and _coverage_answer(verdict.summary_verdict) != Verdict.YES
                ):
                    questions.append(verdict.question)

        prompt: dict = self._get_prompt(
            "generate_reason",
            contradictions=contradictions,
            redundancies=redundancies,
            questions=questions,
            score=format(self.score, ".2f"),
        )

        if len(questions) > 0:
            prompt += f"""Questions the original text can answer but not the summary:
{questions}

"""
        prompt += """JSON:
"""

        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=SummarizationScoreReason,
            extract_schema=lambda s: s.reason,
            extract_json=lambda data: data["reason"],
        )

    def _calculate_score(self, score_type: ScoreType) -> float:
        if score_type == ScoreType.ALIGNMENT:
            # Different from the faithfulness score, this penalizes
            # 'borderline' (full of fluff) summaries.
            score = score_qag_verdicts(
                self,
                self.alignment_verdicts,
                passing=(Verdict.YES,),
                empty_score=0,
            )

        else:
            if self.assessment_questions is None:
                return 1
            total = 0
            coverage_count = 0
            for verdict in self.coverage_verdicts:
                if _coverage_answer(verdict.original_verdict) == Verdict.YES:
                    total += 1
                    if _coverage_answer(verdict.summary_verdict) == Verdict.YES:
                        coverage_count += 1

            if total == 0:
                return 0

            score = coverage_count / total

        return 0 if self.strict_mode and score < self.threshold else score

    async def _a_generate_answers(self, text: str) -> List[str]:
        prompt = self._get_prompt(
            "generate_answers",
            questions=self.assessment_questions,
            text=text,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Answers,
            extract_schema=lambda s: s.answers,
            extract_json=lambda data: data["answers"],
        )

    def _generate_answers(self, text: str) -> List[str]:
        prompt = self._get_prompt(
            "generate_answers",
            questions=self.assessment_questions,
            text=text,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Answers,
            extract_schema=lambda s: s.answers,
            extract_json=lambda data: data["answers"],
        )

    async def _a_generate_assessment_questions(self, text: str) -> List[str]:
        prompt = self._get_prompt(
            "generate_questions",
            text=text,
            n=self.n,
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Questions,
            extract_schema=lambda s: s.questions,
            extract_json=lambda data: data["questions"],
        )

    def _generate_assessment_questions(self, text: str) -> List[str]:
        prompt = self._get_prompt(
            "generate_questions",
            text=text,
            n=self.n,
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Questions,
            extract_schema=lambda s: s.questions,
            extract_json=lambda data: data["questions"],
        )

    async def _a_generate_coverage_verdicts(
        self, test_case: LLMTestCase
    ) -> List[SummarizationCoverageVerdict]:
        if self.assessment_questions is None:
            self.assessment_questions = (
                await self._a_generate_assessment_questions(test_case.input)
            )

        tasks = [
            self._a_generate_answers(test_case.input),
            self._a_generate_answers(test_case.actual_output),
        ]
        results = await asyncio.gather(*tasks)
        original_answers = results[0]
        summary_answers = results[1]

        if not (
            len(original_answers)
            == len(summary_answers)
            == len(self.assessment_questions)
        ):
            raise ValueError(
                "Number of answers generated must match the number of "
                f"assessment questions ({len(self.assessment_questions)}). "
                f"Got {len(original_answers)} for the original text and "
                f"{len(summary_answers)} for the summary."
            )

        coverage_verdicts: List[SummarizationCoverageVerdict] = []
        for i in range(len(original_answers)):
            coverage_verdicts.append(
                SummarizationCoverageVerdict(
                    summary_verdict=summary_answers[i],
                    original_verdict=original_answers[i],
                    question=self.assessment_questions[i],
                )
            )
        return coverage_verdicts

    def _generate_coverage_verdicts(
        self, test_case: LLMTestCase
    ) -> List[SummarizationCoverageVerdict]:
        if self.assessment_questions is None:
            self.assessment_questions = self._generate_assessment_questions(
                test_case.input
            )

        original_answers = self._generate_answers(test_case.input)
        summary_answers = self._generate_answers(test_case.actual_output)

        if not (
            len(original_answers)
            == len(summary_answers)
            == len(self.assessment_questions)
        ):
            raise ValueError(
                "Number of answers generated must match the number of "
                f"assessment questions ({len(self.assessment_questions)}). "
                f"Got {len(original_answers)} for the original text and "
                f"{len(summary_answers)} for the summary."
            )

        coverage_verdicts: List[SummarizationCoverageVerdict] = []
        for i in range(len(original_answers)):
            coverage_verdicts.append(
                SummarizationCoverageVerdict(
                    summary_verdict=summary_answers[i],
                    original_verdict=original_answers[i],
                    question=self.assessment_questions[i],
                )
            )

        return coverage_verdicts

    async def _a_generate_alignment_verdicts(
        self,
    ) -> List[SummarizationAlignmentVerdict]:
        if len(self.claims) == 0:
            return []

        prompt = self._get_prompt(
            "generate_alignment_verdicts",
            summary_claims=self.claims,
            original_text="\n\n".join(self.truths),
        )
        return await a_generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=SummarizationAlignmentVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO_BORDERLINE,
            system_one=self._experimental_system_one_spec(),
        )

    def _generate_alignment_verdicts(
        self,
    ) -> List[SummarizationAlignmentVerdict]:
        if len(self.claims) == 0:
            return []

        prompt = self._get_prompt(
            "generate_alignment_verdicts",
            summary_claims=self.claims,
            original_text="\n\n".join(self.truths),
        )
        return generate_qag_verdicts(
            metric=self,
            prompt=prompt,
            verdict_cls=SummarizationAlignmentVerdict,
            verdicts_cls=Verdicts,
            allowed=YES_NO_BORDERLINE,
            system_one=self._experimental_system_one_spec(),
        )

    def _experimental_system_one_spec(self) -> SystemOneVerdictSpec:
        return SystemOneVerdictSpec(
            instructions=self._get_prompt("_experimental_system_one_verdict"),
            items=self.claims,
            item_key="summary_claim",
            state={"original_text": self.truths},
        )

    def _system_one_eval_spec(
        self, test_case: LLMTestCase
    ) -> Optional[SystemOneEvalSpec]:
        """`system_one` eval mode: the whole metric as one Jev request over
        the original text (`input`) and the summary (`actual_output`):
        alignment and coverage questions, plus one Noul per user-supplied
        assessment question. See EXPERIMENTAL.md."""
        if test_case.multimodal:
            return None
        return SystemOneEvalSpec(
            evaluation_params=self._required_params,
            questions=parse_questions(
                self._get_prompt(
                    "_experimental_system_one_questions",
                    assessment_questions=self.assessment_questions or [],
                )
            ),
        )

    async def _a_generate_truths(self, text: str) -> List[str]:
        # Borrow faithfulness template
        prompt = self._get_prompt(
            "generate_truths",
            template_class="FaithfulnessMetric",
            multimodal=False,
            retrieval_context=text,
            limit=_faithfulness_truths_limit_phrase(
                self.truths_extraction_limit
            ),
            multimodal_instruction=_faithfulness_truths_multimodal_instruction(
                False
            ),
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Truths,
            extract_schema=lambda s: s.truths,
            extract_json=lambda data: data["truths"],
        )

    async def _a_generate_claims(self, text: str) -> List[str]:
        # Borrow faithfulness template
        prompt = self._get_prompt(
            "generate_claims",
            template_class="FaithfulnessMetric",
            multimodal=False,
            actual_output=text,
            multimodal_instruction=_faithfulness_claims_multimodal_instruction(
                False
            ),
        )
        return await a_generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Claims,
            extract_schema=lambda s: s.claims,
            extract_json=lambda data: data["claims"],
        )

    def _generate_truths(self, text: str) -> List[str]:
        # Borrow faithfulness template
        prompt = self._get_prompt(
            "generate_truths",
            template_class="FaithfulnessMetric",
            multimodal=False,
            retrieval_context=text,
            limit=_faithfulness_truths_limit_phrase(
                self.truths_extraction_limit
            ),
            multimodal_instruction=_faithfulness_truths_multimodal_instruction(
                False
            ),
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Truths,
            extract_schema=lambda s: s.truths,
            extract_json=lambda data: data["truths"],
        )

    def _generate_claims(self, text: str) -> List[str]:
        # Borrow faithfulness template
        prompt = self._get_prompt(
            "generate_claims",
            template_class="FaithfulnessMetric",
            multimodal=False,
            actual_output=text,
            multimodal_instruction=_faithfulness_claims_multimodal_instruction(
                False
            ),
        )
        return generate_with_schema_and_extract(
            metric=self,
            prompt=prompt,
            schema_cls=Claims,
            extract_schema=lambda s: s.claims,
            extract_json=lambda data: data["claims"],
        )

    @property
    def __name__(self):
        return "Summarization"
