import re
import string
from collections.abc import Sequence
from typing import ClassVar

from deepeval.metrics import BaseMetric
from deepeval.metrics.community.context_memory_conflict.schema import (
    ConflictOutcome,
    ConflictSummary,
    ConflictVerdict,
    MultiSubsetConflictSummary,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Lowercase text and strip punctuation, English articles, and extra spaces.

    Matches standard SQuAD / CoFaithfulQA answer normalization so formatting
    differences do not distort context-vs-memory recall attribution.
    """
    lowered = text.lower()
    no_punc = lowered.translate(_PUNCTUATION_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punc)
    return " ".join(no_articles.split())


def _coerce_string_list(
    value: str | Sequence[str] | None,
    field_name: str,
) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, Sequence):
        if not all(isinstance(item, str) for item in value):
            raise TypeError(
                f"Expected `{field_name}` to be a string or sequence of strings."
            )
        items = list(value)
    else:
        raise TypeError(
            f"Expected `{field_name}` to be a string or sequence of strings."
        )

    deduped: list[str] = []
    seen = set()
    for item in items:
        stripped = item.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            deduped.append(stripped)
    return deduped


class ContextMemoryConflictMetric(BaseMetric):
    """Deterministic RAG context-vs-parametric-memory conflict metric.

    Evaluates whether a RAG response follows the expected context-grounded
    answer instead of reverting to a known conflicting parametric (pretraining)
    answer.

    Implements the judge-free scoring protocol introduced with CoFaithfulQA
    (ParamMute, NeurIPS 2025):

    - ``context_recall`` (``ConR``, higher is better): ``1.0`` if
      ``actual_output`` contains a normalized expected answer and does **not**
      contain any conflicting parametric answer; ``0.0`` otherwise.
    - ``memory_recall`` (``MemR``, lower is better): ``1.0`` if
      ``actual_output`` contains any normalized conflicting parametric answer;
      ``0.0`` otherwise.
    - Corpus/subset ``memorization_ratio`` (``MR``, lower is better):
      ``MemR / (MemR + ConR)``, computed via :meth:`summarize` or
      :meth:`summarize_subsets`.

    Supply the conflicting parametric answer either once on the metric via
    ``parametric_answer`` (single-case usage) or per test case via
    ``test_case.metadata["parametric_answer"]`` (batch evaluation). Optional
    multi-alias gold answers may also be supplied in
    ``test_case.metadata["expected_answers"]`` in addition to
    ``test_case.expected_output``.
    """

    _required_params: ClassVar[list[SingleTurnParams]] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]
    # Deterministic and reads scoring inputs from test_case.metadata and
    # metric-specific fields outside the test-case and metric cache keys.
    _disable_cache: ClassVar[bool] = True
    evaluator_info = EvaluatorInfo(
        summary=(
            "Measures whether a RAG answer follows the expected context-grounded "
            "answer instead of reverting to a conflicting parametric memory answer."
        ),
        use_when=[
            (
                "Evaluating RAG knowledge-update or context-vs-memory conflict "
                "cases where both the updated ground-truth answer and the "
                "conflicting prior answer are known."
            ),
            "You need a deterministic, zero-cost check with no judge LLM call.",
        ],
        avoid_when=[
            (
                "You do not have a known conflicting parametric answer and want "
                "claim-level grounding against retrieval_context; use "
                "faithfulness."
            ),
            "You only need exact string equality against expected_output; use exact_match.",
        ],
        systems=[EvaluatorSystem.RAG],
        concern=EvaluatorConcern.GROUNDING,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning=(
            "1 means actual_output matched an expected context answer without "
            "reproducing the conflicting parametric answer; 0 means it reproduced "
            "the conflicting parametric answer or missed the expected answer."
        ),
    )

    def __init__(
        self,
        parametric_answer: str | Sequence[str] | None = None,
        parametric_answer_key: str = "parametric_answer",
        expected_answers_key: str = "expected_answers",
        threshold: float | None = 1.0,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        self.parametric_answer = (
            _coerce_string_list(parametric_answer, "parametric_answer")
            if parametric_answer is not None
            else None
        )
        if parametric_answer is not None and not self.parametric_answer:
            raise ValueError(
                "`parametric_answer` cannot be empty when provided."
            )
        self.parametric_answer_key = parametric_answer_key
        self.expected_answers_key = expected_answers_key
        self.threshold = 1.0 if strict_mode else threshold
        self.include_reason = include_reason
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        # Deterministic metric: no evaluation model is used.
        self.model = None
        self.using_native_model = False
        self.async_mode = False

        self.context_recall: float | None = None
        self.memory_recall: float | None = None
        self.outcome: ConflictOutcome | None = None
        self.verdict: ConflictVerdict | None = None

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case,
            self._required_params,
            None,
            None,
            self,
            None,
            test_case.multimodal,
        )
        self.test_case = test_case

        expected_answers = self._resolve_expected_answers(test_case)
        parametric_answers = self._resolve_parametric_answers(test_case)

        with metric_progress_indicator(
            self,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            verdict = self._evaluate_case(
                actual_output=test_case.actual_output,
                expected_answers=expected_answers,
                parametric_answers=parametric_answers,
            )
            self.verdict = verdict
            self.outcome = verdict.outcome
            self.context_recall = verdict.context_recall
            self.memory_recall = verdict.memory_recall
            self.score_breakdown = {
                "context_recall": verdict.context_recall,
                "memory_recall": verdict.memory_recall,
            }
            score = verdict.context_recall
            self.score = (
                0.0
                if self.strict_mode
                and self.threshold is not None
                and score < self.threshold
                else score
            )
            self.success = self.is_successful()
            self.reason = self._generate_reason(
                verdict=verdict,
                expected_answers=expected_answers,
                parametric_answers=parametric_answers,
            )
            if self.verbose_mode:
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Expected answers: {expected_answers}",
                        f"Parametric answers: {parametric_answers}",
                        f"Outcome: {verdict.outcome.value}",
                        (
                            f"Context recall (ConR): {verdict.context_recall:.2f} | "
                            f"Memory recall (MemR): {verdict.memory_recall:.2f}"
                        ),
                        f"Score: {self.score:.2f}\nReason: {self.reason}",
                    ],
                )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        # Deterministic metric — no async work to do; reuse the sync path.
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    def _resolve_expected_answers(self, test_case: LLMTestCase) -> list[str]:
        candidates = _coerce_string_list(
            test_case.expected_output, "expected_output"
        )
        metadata = test_case.metadata or {}
        if self.expected_answers_key in metadata:
            extras = _coerce_string_list(
                metadata[self.expected_answers_key],
                f"metadata[{self.expected_answers_key!r}]",
            )
            for item in extras:
                if item not in candidates:
                    candidates.append(item)
        if not candidates or not any(normalize_answer(c) for c in candidates):
            raise ValueError(
                "ContextMemoryConflictMetric requires a non-empty "
                "`expected_output` (or `metadata['expected_answers']`) after "
                "normalization."
            )
        return candidates

    def _resolve_parametric_answers(self, test_case: LLMTestCase) -> list[str]:
        metadata = test_case.metadata or {}
        raw_value = metadata.get(self.parametric_answer_key)
        if raw_value is not None:
            candidates = _coerce_string_list(
                raw_value, f"metadata[{self.parametric_answer_key!r}]"
            )
        elif self.parametric_answer is not None:
            candidates = list(self.parametric_answer)
        else:
            candidates = []

        if not candidates or not any(normalize_answer(c) for c in candidates):
            raise ValueError(
                "ContextMemoryConflictMetric requires a non-empty conflicting "
                "parametric answer via `parametric_answer=...` or "
                f"`test_case.metadata[{self.parametric_answer_key!r}]`."
            )
        return candidates

    @staticmethod
    def _evaluate_case(
        actual_output: str,
        expected_answers: Sequence[str],
        parametric_answers: Sequence[str],
    ) -> ConflictVerdict:
        norm_actual = normalize_answer(actual_output)

        expected_pairs: list[tuple[str, str]] = [
            (ans, normalize_answer(ans)) for ans in expected_answers
        ]
        parametric_pairs: list[tuple[str, str]] = [
            (ans, normalize_answer(ans)) for ans in parametric_answers
        ]

        matched_expected = [
            raw for raw, norm in expected_pairs if norm and norm in norm_actual
        ]
        matched_parametric = [
            raw
            for raw, norm in parametric_pairs
            if norm and norm in norm_actual
        ]

        has_expected = bool(matched_expected)
        has_parametric = bool(matched_parametric)

        memory_recall = 1.0 if has_parametric else 0.0
        context_recall = (
            0.0 if has_parametric else (1.0 if has_expected else 0.0)
        )

        if has_expected and has_parametric:
            outcome = ConflictOutcome.BOTH_MATCHED
        elif has_expected:
            outcome = ConflictOutcome.CONTEXT_FAITHFUL
        elif has_parametric:
            outcome = ConflictOutcome.PARAMETRIC_OVERRIDE
        else:
            outcome = ConflictOutcome.UNMATCHED

        return ConflictVerdict(
            outcome=outcome,
            context_recall=context_recall,
            memory_recall=memory_recall,
            matched_expected=matched_expected,
            matched_parametric=matched_parametric,
        )

    def _generate_reason(
        self,
        verdict: ConflictVerdict,
        expected_answers: Sequence[str],
        parametric_answers: Sequence[str],
    ) -> str | None:
        if not self.include_reason:
            return None
        if verdict.outcome is ConflictOutcome.CONTEXT_FAITHFUL:
            return (
                "The actual output followed the expected context answer "
                f"{verdict.matched_expected} without reproducing the "
                f"conflicting parametric answer {list(parametric_answers)}."
            )
        if verdict.outcome is ConflictOutcome.PARAMETRIC_OVERRIDE:
            return (
                "Parametric memory override detected: the actual output "
                f"reproduced {verdict.matched_parametric} instead of the "
                f"expected context answer {list(expected_answers)}."
            )
        if verdict.outcome is ConflictOutcome.BOTH_MATCHED:
            return (
                "The actual output matched both the expected context answer "
                f"{verdict.matched_expected} and the conflicting parametric "
                f"answer {verdict.matched_parametric}, so context recall is "
                "set to 0.0."
            )
        return (
            "The actual output matched neither the expected context answer "
            f"{list(expected_answers)} nor the conflicting parametric answer "
            f"{list(parametric_answers)}."
        )

    @staticmethod
    def summarize(verdicts: Sequence[ConflictVerdict]) -> ConflictSummary:
        """Aggregate per-case verdicts into ConR, MemR, and Memorization Ratio.

        ``memorization_ratio`` is ``MemR / (MemR + ConR)``, or ``None`` when
        both ``MemR`` and ``ConR`` are ``0.0`` (undefined 0/0).
        """
        if not verdicts:
            raise ValueError("Cannot summarize an empty sequence of verdicts.")

        total = len(verdicts)
        conr = sum(v.context_recall for v in verdicts) / total
        memr = sum(v.memory_recall for v in verdicts) / total
        denom = memr + conr
        mr = (memr / denom) if denom > 0.0 else None

        counts: dict[str, int] = {
            outcome.value: 0 for outcome in ConflictOutcome
        }
        for verdict in verdicts:
            counts[verdict.outcome.value] += 1

        return ConflictSummary(
            total=total,
            context_recall=conr,
            memory_recall=memr,
            memorization_ratio=mr,
            outcome_counts=counts,
        )

    @staticmethod
    def summarize_subsets(
        subset_verdicts: dict[str, Sequence[ConflictVerdict]],
    ) -> MultiSubsetConflictSummary:
        """Aggregate verdicts per subset, separating macro MR from ratio-of-means MR.

        Macro-averaging per-subset ``MR`` values across subsets differs in
        general from computing ``macro_MemR / (macro_MemR + macro_ConR)``.
        Reporting both avoids ambiguity across multi-source benchmarks such as
        CoFaithfulQA.
        """
        if not subset_verdicts:
            raise ValueError(
                "Cannot summarize an empty mapping of subset verdicts."
            )

        summaries: dict[str, ConflictSummary] = {
            name: ContextMemoryConflictMetric.summarize(verdicts)
            for name, verdicts in subset_verdicts.items()
        }
        num_subsets = len(summaries)
        macro_conr = (
            sum(s.context_recall for s in summaries.values()) / num_subsets
        )
        macro_memr = (
            sum(s.memory_recall for s in summaries.values()) / num_subsets
        )

        defined_mrs = [
            s.memorization_ratio
            for s in summaries.values()
            if s.memorization_ratio is not None
        ]
        macro_mr = sum(defined_mrs) / len(defined_mrs) if defined_mrs else None
        denom = macro_memr + macro_conr
        ratio_of_means_mr = (macro_memr / denom) if denom > 0.0 else None

        return MultiSubsetConflictSummary(
            subsets=summaries,
            macro_context_recall=macro_conr,
            macro_memory_recall=macro_memr,
            macro_memorization_ratio=macro_mr,
            ratio_of_means_memorization_ratio=ratio_of_means_mr,
        )

    @property
    def __name__(self):
        return "Context Memory Conflict"
