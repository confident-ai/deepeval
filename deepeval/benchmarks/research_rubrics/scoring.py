"""Scoring for ResearchRubrics (Sharma et al., ICLR 2026, arXiv 2511.07685).

Each prompt comes with weighted rubric criteria. A judge marks every criterion
as satisfied or not (binary), or also "partially satisfied" (ternary). The
prompt's compliance score is

    sum(criterion_score * weight) / sum(positive weights)

which matches ``calculate_compliance_score.py`` in the reference code
(github.com/scaleapi/researchrubrics). Negative weights describe flaws
("The response recommends illegal activity", weight -5): when such a criterion
is satisfied the flaw is present, so its weight is subtracted. A prompt's score
can therefore fall below 0.
"""

import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Literal, Optional

Grading = Literal["binary", "ternary"]

SATISFIED = "Satisfied"
PARTIALLY_SATISFIED = "Partially Satisfied"
NOT_SATISFIED = "Not Satisfied"

VERDICT_SCORES: Dict[str, Dict[str, float]] = {
    "binary": {SATISFIED: 1.0, NOT_SATISFIED: 0.0},
    "ternary": {SATISFIED: 1.0, PARTIALLY_SATISFIED: 0.5, NOT_SATISFIED: 0.0},
}

# The paper treats criteria with |weight| >= 4 as mandatory.
MANDATORY_WEIGHT = 4


def normalise_verdict(raw: Optional[str], grading: Grading) -> Optional[str]:
    """Map a judge's verdict to a canonical label, or ``None`` if it can't be read.

    Accepts case and punctuation variants ("satisfied.", "NOT SATISFIED",
    "Partially satisfied - the report ..."). Checks "not" and "partial" before
    "satisfied", because both contain that word. A partial verdict under binary
    grading is not a valid answer, so it returns ``None``.
    """
    text = re.sub(r"[^a-z ]", " ", str(raw or "").lower())
    text = " ".join(text.split())
    if not text:
        return None
    if text.startswith(("not satisfied", "unsatisfied", "not met")):
        verdict = NOT_SATISFIED
    elif text.startswith(("partially satisfied", "partial", "partly")):
        verdict = PARTIALLY_SATISFIED
    elif text.startswith(("satisfied", "fully satisfied", "met")):
        verdict = SATISFIED
    else:
        return None
    return verdict if verdict in VERDICT_SCORES[grading] else None


@dataclass
class CriterionResult:
    sample_id: str
    criterion: str
    weight: float
    axis: Optional[str] = None
    domain: Optional[str] = None
    verdict: Optional[str] = (
        None  # canonical label, None if unreadable or failed
    )
    raw_verdict: Optional[str] = None  # exactly what the judge said
    reason: Optional[str] = None
    error: Optional[str] = None  # set when the judge call or parsing failed
    raw_output: Optional[str] = (
        None  # the judge's full reply, kept when parsing fails
    )

    @property
    def is_mandatory(self) -> bool:
        return abs(self.weight) >= MANDATORY_WEIGHT

    @property
    def unscored(self) -> bool:
        """True when the judge failed or gave a verdict that couldn't be read."""
        return self.verdict is None

    def score(self, grading: Grading) -> Optional[float]:
        return (
            None
            if self.verdict is None
            else VERDICT_SCORES[grading][self.verdict]
        )


def compliance_score(
    results: Iterable[CriterionResult],
    grading: Grading,
    unscored_as_zero: bool = True,
) -> Optional[float]:
    """Weighted compliance for one prompt (or any group of criteria).

    ``unscored_as_zero=True`` follows the reference code, where a failed judge
    call scores 0 and its weight stays in the denominator. With ``False``,
    unscored criteria are left out of both numerator and denominator.
    Returns ``None`` when no positive weight remains (nothing to normalise by).
    """
    numerator = 0.0
    denominator = 0.0
    for r in results:
        s = r.score(grading)
        if s is None:
            if not unscored_as_zero:
                continue
            s = 0.0
        numerator += s * r.weight
        if r.weight > 0:
            denominator += r.weight
    return numerator / denominator if denominator > 0 else None


def mean_compliance(
    results: Iterable[CriterionResult],
    grading: Grading,
    unscored_as_zero: bool = True,
) -> Optional[float]:
    """Average of per-prompt compliance scores: the paper's headline number."""
    per_prompt = [
        s
        for s in per_prompt_scores(results, grading, unscored_as_zero).values()
        if s is not None
    ]
    return sum(per_prompt) / len(per_prompt) if per_prompt else None


def per_prompt_scores(
    results: Iterable[CriterionResult],
    grading: Grading,
    unscored_as_zero: bool = True,
) -> Dict[str, Optional[float]]:
    return {
        sample_id: compliance_score(group, grading, unscored_as_zero)
        for sample_id, group in _group(results, lambda r: r.sample_id).items()
    }


def breakdown(
    results: Iterable[CriterionResult],
    key: Callable[[CriterionResult], str],
    grading: Grading,
    unscored_as_zero: bool = True,
) -> Dict[str, Optional[float]]:
    """Mean per-prompt compliance within each group (e.g. by domain).

    For criterion-level groups such as axis, each prompt's criteria in that
    group are scored together, then averaged across prompts.
    """
    out = {}
    for name, group in _group(results, key).items():
        out[name] = mean_compliance(group, grading, unscored_as_zero)
    return out


def _group(
    results: Iterable[CriterionResult], key: Callable[[CriterionResult], str]
) -> Dict[str, List[CriterionResult]]:
    groups: Dict[str, List[CriterionResult]] = {}
    for r in results:
        groups.setdefault(key(r), []).append(r)
    return groups
