import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union

from deepeval.metrics import BaseMetric
from deepeval.metrics.community.scientific_citation.resolver import (
    CrossrefOpenAlexResolver,
    DEFAULT_NEGATIVE_TTL_DAYS,
    DEFAULT_TIMEOUT,
    DEFAULT_TITLE_FOUND,
    DEFAULT_TITLE_OK,
    LookupCache,
    ReferenceResolver,
    extract_citations,
    verify_citation,
)
from deepeval.metrics.community.scientific_citation.schema import (
    CitationCheckResult,
    CitationStatus,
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
    EvaluatorTarget,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams


class ScientificCitationMetric(BaseMetric):
    """Deterministically verifies DOIs and bibliographic citations in ``actual_output``.

    Unlike ``CitationFaithfulnessMetric`` (which asks an LLM whether ``[N]``
    markers align with retrieved passages), this metric extracts bare DOIs,
    ``doi.org`` URLs, BibTeX entries, and optional structured citation records
    from ``metadata["citations"]``, then resolves each reference
    deterministically against Crossref and OpenAlex (or a custom ``resolver``).

    Every extracted citation receives one of four explicit verdicts:

    - ``verified``: the DOI or title resolved and all supplied metadata fields
      (title, first author, publication year) match the canonical record.
    - ``mismatch``: a record matched, but title, first author, year, or DOI
      differs from the canonical metadata.
    - ``not_found``: upstream lookup succeeded and no matching DOI or title
      exists (hallucinated / ghost citation).
    - ``unverified``: a network outage or offline cache miss prevented
      verification. Unverified references are never conflated with fabricated
      citations; set ``fail_on_unverified=True`` to fail closed in CI.

    This metric makes zero LLM calls, requires no API key, and supports an
    atomic on-disk JSON cache with negative TTL for fast repeatable CI gates.
    """

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary=(
            "Deterministically verifies DOIs, BibTeX entries, and structured "
            "scientific references in actual_output against Crossref and "
            "OpenAlex without calling an LLM."
        ),
        use_when=[
            "Evaluating research, literature-review, or scientific RAG outputs for hallucinated DOIs or wrong bibliographic metadata.",
            "You need a repeatable, zero-LLM CI gate on cited papers with optional offline caching.",
        ],
        avoid_when=[
            "You want to check whether inline [N] markers match passages in retrieval_context; use citation_faithfulness.",
            "The output contains no scientific DOIs, BibTeX blocks, or structured bibliographic citations.",
        ],
        concern=EvaluatorConcern.GROUNDING,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning=(
            "Share of evaluated scientific citations verified cleanly against "
            "canonical bibliographic records (1.0 when all pass; configurable "
            "via score_when_no_citations when none are present)."
        ),
    )

    def __init__(
        self,
        threshold: Optional[float] = 1.0,
        cache_dir: Optional[Union[str, Path]] = None,
        offline: bool = False,
        negative_ttl_days: float = DEFAULT_NEGATIVE_TTL_DAYS,
        timeout: float = DEFAULT_TIMEOUT,
        title_threshold: float = DEFAULT_TITLE_OK,
        title_found_threshold: float = DEFAULT_TITLE_FOUND,
        fail_on_unverified: bool = False,
        score_when_no_citations: float = 1.0,
        resolver: Optional[ReferenceResolver] = None,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        if not 0.0 <= title_threshold <= 1.0:
            raise ValueError("title_threshold must be between 0.0 and 1.0")
        if not 0.0 <= title_found_threshold <= 1.0:
            raise ValueError(
                "title_found_threshold must be between 0.0 and 1.0"
            )
        if not 0.0 <= score_when_no_citations <= 1.0:
            raise ValueError(
                "score_when_no_citations must be between 0.0 and 1.0"
            )
        if negative_ttl_days < 0:
            raise ValueError("negative_ttl_days must be non-negative")
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.threshold = 1.0 if strict_mode else threshold
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.offline = offline
        self.negative_ttl_days = negative_ttl_days
        self.timeout = timeout
        self.title_threshold = title_threshold
        self.title_found_threshold = title_found_threshold
        self.fail_on_unverified = fail_on_unverified
        self.score_when_no_citations = score_when_no_citations
        self.include_reason = include_reason
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky

        if resolver is not None:
            self.resolver: ReferenceResolver = resolver
        else:
            cache = LookupCache(
                self.cache_dir,
                offline=self.offline,
                negative_ttl=timedelta(days=self.negative_ttl_days),
            )
            self.resolver = CrossrefOpenAlexResolver(
                cache=cache, timeout=self.timeout
            )

        # Deterministic metric: no LLM judge is used.
        self.model = None
        self.using_native_model = False
        self.async_mode = False
        self.results: List[CitationCheckResult] = []
        self.summary: Dict[str, int] = {}

    @property
    def cache_options(self) -> Dict[str, object]:
        return {
            "offline": self.offline,
            "negative_ttl_days": self.negative_ttl_days,
            "title_threshold": self.title_threshold,
            "title_found_threshold": self.title_found_threshold,
            "fail_on_unverified": self.fail_on_unverified,
            "score_when_no_citations": self.score_when_no_citations,
        }

    def _evaluate(self, test_case: LLMTestCase) -> float:
        metadata = test_case.metadata or {}
        structured = (
            metadata.get("citations") if isinstance(metadata, dict) else None
        )
        entries = extract_citations(
            test_case.actual_output or "",
            structured_citations=(
                structured if isinstance(structured, list) else None
            ),
        )
        self.results = [
            verify_citation(
                entry,
                self.resolver,
                title_threshold=self.title_threshold,
                title_found_threshold=self.title_found_threshold,
            )
            for entry in entries
        ]
        self.summary = {
            status.value: sum(1 for r in self.results if r.status == status)
            for status in CitationStatus
        }

        score = self._calculate_score()
        self.score = (
            0.0
            if self.strict_mode
            and self.threshold is not None
            and score < self.threshold
            else score
        )
        self.success = self.is_successful()
        self.reason = self._generate_reason()
        self.verbose_logs = construct_verbose_logs(
            self,
            steps=[
                f"Extracted citations ({len(self.results)}): "
                f"{[r.key for r in self.results]}",
                f"Summary: {self.summary}",
                *[
                    f"- [{r.status.value}] {r.key}: {'; '.join(r.notes) or 'ok'}"
                    for r in self.results
                ],
                f"Score: {self.score}\nReason: {self.reason}",
            ],
        )
        return self.score

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case, self._required_params, None, None, self
        )
        self.test_case = test_case
        with metric_progress_indicator(
            self,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            return self._evaluate(test_case)

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case, self._required_params, None, None, self
        )
        self.test_case = test_case
        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            return await asyncio.to_thread(self._evaluate, test_case)

    def _calculate_score(self) -> float:
        if not self.results:
            return self.score_when_no_citations
        verified = self.summary[CitationStatus.VERIFIED.value]
        unverified = self.summary[CitationStatus.UNVERIFIED.value]
        total = len(self.results)
        evaluated = total if self.fail_on_unverified else (total - unverified)
        if evaluated == 0:
            return 0.0 if self.fail_on_unverified else 1.0
        return verified / evaluated

    def _generate_reason(self) -> Optional[str]:
        if not self.include_reason:
            return None
        if not self.results:
            return (
                "No scientific DOIs, BibTeX entries, or structured citations "
                "were found in actual_output."
            )
        verified = self.summary[CitationStatus.VERIFIED.value]
        mismatch = self.summary[CitationStatus.MISMATCH.value]
        not_found = self.summary[CitationStatus.NOT_FOUND.value]
        unverified = self.summary[CitationStatus.UNVERIFIED.value]

        parts = [
            f"Verified {verified}/{len(self.results)} citation(s) "
            f"(mismatch={mismatch}, not_found={not_found}, unverified={unverified})."
        ]
        issues = [
            f"{r.key} [{r.status.value}: {'; '.join(r.notes)}]"
            for r in self.results
            if r.status != CitationStatus.VERIFIED
        ]
        if issues:
            parts.append("Issues: " + " | ".join(issues[:5]))
            if len(issues) > 5:
                parts.append(f"...and {len(issues) - 5} more.")
        return " ".join(parts)

    @property
    def __name__(self):
        return "Scientific Citation"
