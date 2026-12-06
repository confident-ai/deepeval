"""How many independent judges does a panel of metrics hold?

Experimental: ``panel_independence()`` runs only with
``DEEPEVAL_MODE=experimental`` and may change or break between releases.

When several judges score the same test cases, their agreement is easy to read
as confidence, but judges that share blind spots agree as well.
``panel_independence()`` takes the result of an ``evaluate()`` run in which
several judges gave a verdict on the same test cases, and reports how many
independent judges the panel holds, beside what the test cases alone explain.
With expected verdicts it also reports each judge's accuracy, the majority's,
how strongly the judges' errors go together, Kish's effective number of judges,
and on how many test cases every judge was wrong at once. With a category per
test case it reports the same for each category.

The numbers follow sections 1 to 6b of the yoriai-measure-v2 specification
(https://github.com/ogasurfproject-jpg/yoriai/blob/main/SPEC.md): every sum
runs left to right and the random draws come from SHA-256 in counter mode, so
the results are the same in every Python version and match the
specification's conformance vectors. Standard library only; nothing is sent
anywhere.
"""

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from deepeval.config.mode import is_experimental
from deepeval.errors import DeepEvalError
from deepeval.evaluate.types import EvaluationResult, TestResult

BASELINE_DRAWS = 2000
PASS = "pass"
FAIL = "fail"

# The default seed of the specification (section 5): the same verdicts give
# the same baseline in every implementation that follows it.
_SPEC_SEED_PREFIX = "yoriai-mcp|"
# Section 1: the abstain words when the input names none.
_SPEC_ABSTAIN_WORDS = frozenset(
    {
        "",
        "abstain",
        "unknown",
        "判断できない",
        "棄権",
        "わからない",
        "分からない",
        "n/a",
        "none",
    }
)
_ADDED_LABEL = "(other)"


@dataclass(frozen=True)
class BaselineRange:
    """Effective judges over ``draws`` random deals: their mean and the
    2.5th and 97.5th percentiles."""

    mean: float
    p2_5: float
    p97_5: float
    draws: int


@dataclass(frozen=True)
class ExpectedVerdictResult:
    """How the judges did against the expected verdicts.

    ``test_cases`` counts the test cases with an expected verdict.
    ``mean_error_phi`` is the mean correlation of the judges' errors over the
    pairs of judges for which it is defined (``pairs_used`` of
    ``pairs_possible``). ``all_wrong`` counts the test cases, among the
    ``joint_test_cases`` on which two or more judges gave a verdict, where
    every judge that gave one was wrong. When ``pairs_used`` is below
    ``pairs_possible``, or ``kish_above_judges`` is true, read ``all_wrong``
    and the accuracies before the Kish number.
    """

    test_cases: int
    accuracy: Dict[str, Optional[float]]
    best_single_accuracy: Optional[float]
    majority_accuracy: float
    split_test_cases: int
    mean_error_phi: Optional[float]
    pairs_used: int
    pairs_possible: int
    kish_effective_judges: Optional[float]
    kish_above_judges: bool
    joint_test_cases: int
    all_wrong: int
    all_wrong_share: Optional[float]


@dataclass(frozen=True)
class PanelIndependence:
    """One panel of judges on one set of test cases.

    ``effective_judges`` runs from 1 (every judge gives the same verdicts) to
    the number of judges. ``item_baseline`` is what the test cases alone
    explain: each test case keeps its verdicts, which are dealt out among the
    judges at random. ``reading`` is ``"below"``, ``"within"`` or ``"above"``
    its 95% range, or ``"none"`` when no judge gave a verdict.
    """

    judges: List[str]
    test_cases: int
    effective_judges: float
    item_baseline: BaselineRange
    reading: str
    mean_pairwise_agreement: float
    missing_verdict_rate: float
    seed: str
    expected: Optional[ExpectedVerdictResult] = None

    def summary(self) -> str:
        n = len(self.judges)
        if self.reading == "none":
            return "%d judges, %d test cases: no judge gave a verdict." % (
                n,
                self.test_cases,
            )
        b = self.item_baseline
        lines = [
            "%d judges on %d test cases hold %s judges' worth of independent "
            "judgement. If each test case kept its verdicts and they were "
            "dealt out among the judges at random, the panel would hold %s "
            "(95%% range %s to %s); %s"
            % (
                n,
                self.test_cases,
                _fmt(self.effective_judges),
                _fmt(b.mean),
                _fmt(b.p2_5),
                _fmt(b.p97_5),
                _READINGS[self.reading],
            )
        ]
        e = self.expected
        if e is not None:
            lines.append(
                "Against the expected verdicts of %d test cases: best judge %s, "
                "majority %s, mean error correlation %s, Kish's effective "
                "number %s of %d. On %d of the %d test cases that two or more "
                "judges judged, every judge was wrong."
                % (
                    e.test_cases,
                    _fmt(e.best_single_accuracy),
                    _fmt(e.majority_accuracy),
                    _fmt(e.mean_error_phi),
                    _fmt(e.kish_effective_judges),
                    n,
                    e.all_wrong,
                    e.joint_test_cases,
                )
            )
            if e.pairs_used < e.pairs_possible:
                lines.append(
                    "The error correlation is defined for %d of %d pairs of "
                    "judges, so read the accuracies and the test cases every "
                    "judge got wrong before the Kish number."
                    % (e.pairs_used, e.pairs_possible)
                )
            elif e.kish_above_judges:
                lines.append(
                    "The Kish number is above the number of judges, so read "
                    "the accuracies and the test cases every judge got wrong "
                    "before it."
                )
        return "\n".join(lines)


@dataclass(frozen=True)
class PanelIndependenceReport:
    """The whole run, and each category on its own. ``skipped_categories``
    says why a category has no result (for example, fewer than two test
    cases)."""

    overall: PanelIndependence
    by_category: Dict[str, PanelIndependence]
    skipped_categories: Dict[str, str]

    def summary(self) -> str:
        parts = [self.overall.summary()]
        for name, result in self.by_category.items():
            parts.append("[%s] %s" % (name, result.summary()))
        for name, why in self.skipped_categories.items():
            parts.append("[%s] skipped: %s" % (name, why))
        return "\n\n".join(parts)


_READINGS = {
    "below": "below that range: some judges agree with each other more than "
    "the test cases explain.",
    "within": "within that range, so this does not show that the judges "
    "depend on each other.",
    "above": "above that range: the judges are more spread out than the test "
    "cases explain.",
}


def panel_independence(
    result: Union[EvaluationResult, Sequence[TestResult]],
    *,
    judges: Optional[Sequence[str]] = None,
    expected_key: Optional[str] = None,
    category_key: Optional[str] = None,
    classifiers: bool = False,
    seed: Optional[str] = None,
    baseline_draws: int = BASELINE_DRAWS,
) -> PanelIndependenceReport:
    """Measure how many independent judges an ``evaluate()`` run holds.

    Each metric is a judge, told apart by its name and its evaluation model
    (``"Correctness [GEval] (gpt-4.1)"``), and its verdict on a test case is
    ``"pass"`` or ``"fail"``. A metric that errored, or has no threshold and
    so no pass or fail, gives no verdict on that test case. With
    ``classifiers=True`` the judges are the classifiers instead, and a
    verdict is the label a classifier gave.

    Args:
        result: what ``evaluate()`` returned, or its ``test_results``.
            Every test case needs a unique name.
        judges: the judges to keep, by the names above; all by default.
        expected_key: a key of the test case ``metadata`` that holds the
            expected verdict: ``True`` or ``"pass"``, ``False`` or
            ``"fail"``, or a label with ``classifiers=True``. Classifiers
            fall back to the expected label they were given.
        category_key: a key of the test case ``metadata`` that holds a
            category; each category is then measured on its own as well.
        seed: fixes the random deals of the baseline. By default it is
            derived from the verdicts, so the same run gives the same
            numbers. A category uses ``seed + "|" + category``.
        baseline_draws: random deals of the baseline. The specification
            fixes 2000; fewer run faster, and the numbers then differ from
            other implementations.

    Raises:
        DeepEvalError: unless ``DEEPEVAL_MODE=experimental``.
        ValueError: when the run does not hold a panel to measure.
    """
    if not is_experimental():
        raise DeepEvalError(
            "panel_independence() is experimental: set "
            "DEEPEVAL_MODE=experimental (or run `deepeval set-mode "
            "experimental`) to use it."
        )
    if baseline_draws < 1:
        raise ValueError("baseline_draws must be 1 or more")
    test_results = (
        result.test_results
        if isinstance(result, EvaluationResult)
        else list(result)
    )
    votes, gold, categories = _collect(
        test_results, judges, expected_key, category_key, classifiers
    )
    options = [FAIL, PASS] if not classifiers else None
    if len(votes) < 2:
        raise ValueError(
            "panel_independence() needs two or more judges on the same test "
            "cases; found %s" % (", ".join(sorted(votes)) or "none")
        )
    overall = _measure(
        votes,
        options=options,
        abstain=frozenset(),
        gold=gold or None,
        seed=seed,
        draws=baseline_draws,
    )
    by_category: Dict[str, PanelIndependence] = {}
    skipped: Dict[str, str] = {}
    for name in sorted(categories):
        members = set(categories[name])
        sub = {
            judge: {t: v for t, v in cast.items() if t in members}
            for judge, cast in votes.items()
        }
        sub = {judge: cast for judge, cast in sub.items() if cast}
        cases = set(t for cast in sub.values() for t in cast)
        if len(sub) < 2 or len(cases) < 2:
            skipped[name] = (
                "needs two or more judges and two or more test cases; has "
                "%d and %d" % (len(sub), len(cases))
            )
            continue
        sub_gold = {t: g for t, g in gold.items() if t in cases}
        try:
            by_category[name] = _measure(
                sub,
                options=options,
                abstain=frozenset(),
                gold=sub_gold or None,
                seed="%s|%s" % (seed, name) if seed else None,
                draws=baseline_draws,
            )
        except ValueError as e:
            skipped[name] = str(e)
    return PanelIndependenceReport(
        overall=overall, by_category=by_category, skipped_categories=skipped
    )


def _collect(
    test_results: Sequence[TestResult],
    keep: Optional[Sequence[str]],
    expected_key: Optional[str],
    category_key: Optional[str],
    classifiers: bool,
) -> Tuple[
    Dict[str, Dict[str, Optional[str]]],
    Dict[str, Optional[str]],
    Dict[str, List[str]],
]:
    votes: Dict[str, Dict[str, Optional[str]]] = {}
    gold: Dict[str, Optional[str]] = {}
    categories: Dict[str, List[str]] = {}
    found = set()
    names = set()
    for tr in test_results:
        name = tr.name
        if name in names:
            raise ValueError(
                "two test results are both named %r: give each test case a "
                "unique name" % name
            )
        names.add(name)
        cast: Dict[str, Optional[str]] = {}
        labels = set()
        for judge, verdict, expected_label in _verdicts(tr, classifiers):
            found.add(judge)
            if keep is not None and judge not in keep:
                continue
            if judge in cast:
                raise ValueError(
                    "test case %r has two judges named %r: give them "
                    "distinct names" % (name, judge)
                )
            cast[judge] = verdict
            if expected_label is not None:
                labels.add(expected_label)
        if not cast:
            continue
        for judge, verdict in cast.items():
            votes.setdefault(judge, {})[name] = verdict
        metadata = tr.metadata or {}
        if expected_key is not None:
            gold[name] = _expected_value(
                name, metadata.get(expected_key), classifiers
            )
        elif classifiers:
            if len(labels) > 1:
                raise ValueError(
                    "the classifiers of test case %r expect different labels "
                    "(%s): give one expected label through expected_key"
                    % (name, ", ".join(sorted(labels)))
                )
            gold[name] = labels.pop() if labels else None
        if category_key is not None:
            category = metadata.get(category_key)
            if category is not None:
                categories.setdefault(str(category), []).append(name)
    if keep is not None:
        missing = sorted(set(keep) - found)
        if missing:
            raise ValueError(
                "no judge named %s; the run has %s"
                % (", ".join(missing), ", ".join(sorted(found)) or "none")
            )
    gold = {t: g for t, g in gold.items() if g is not None}
    if expected_key is not None and not gold:
        raise ValueError(
            "no test case has an expected verdict under metadata key %r"
            % expected_key
        )
    return votes, gold, categories


def _verdicts(
    tr: TestResult, classifiers: bool
) -> Iterable[Tuple[str, Optional[str], Optional[str]]]:
    if classifiers:
        # A classifier that gives several labels gives one Classification per
        # label, and only the first carries the model and the error. So an
        # entry without a model that follows one with the same name is
        # another label of the same classifier, not another judge.
        groups: List[list] = []
        for c in tr.classifications or []:
            if (
                groups
                and c.evaluation_model is None
                and c.name == groups[-1][0].name
            ):
                groups[-1].append(c)
            else:
                groups.append([c])
        for group in groups:
            first = group[0]
            judge = _judge_name(first.name, first.evaluation_model)
            # An error, or more than one label, is no single verdict.
            if first.error is not None or len(group) > 1:
                label = None
            else:
                label = first.label
            expected = first.expected_label
            yield judge, label, expected if isinstance(expected, str) else None
        return
    for md in tr.metrics_data or []:
        if getattr(md, "expectations_data", None) is not None:
            # An Expectations check asks a different question of each test
            # case, so it is not a judge of the same thing.
            continue
        judge = _judge_name(md.name, md.evaluation_model)
        if md.error is not None or md.success is None:
            yield judge, None, None
        else:
            yield judge, PASS if md.success else FAIL, None


def _judge_name(name: str, model: Optional[str]) -> str:
    return "%s (%s)" % (name, model) if model else name


def _expected_value(name: str, value, classifiers: bool) -> Optional[str]:
    if value is None:
        return None
    if classifiers:
        if isinstance(value, str):
            return value
    elif isinstance(value, bool):
        return PASS if value else FAIL
    elif isinstance(value, str) and value.strip().lower() in (PASS, FAIL):
        return value.strip().lower()
    raise ValueError(
        "the expected verdict of test case %r must be %s; got %r"
        % (
            name,
            "a label" if classifiers else "True, False, 'pass' or 'fail'",
            value,
        )
    )


# ---------------------------------------------------------------------------
# The computation of yoriai-measure-v2, sections 1 to 6b. Judges are the
# specification's voters, test cases its questions, verdicts its choices.
# ---------------------------------------------------------------------------


def _measure(
    votes: Dict[str, Dict[str, Optional[str]]],
    *,
    options: Optional[Sequence[str]] = None,
    abstain: Optional[FrozenSet[str]] = None,
    gold: Optional[Dict[str, Optional[str]]] = None,
    seed: Optional[str] = None,
    draws: int = BASELINE_DRAWS,
) -> PanelIndependence:
    """``votes`` maps judge -> test case -> verdict, ``None`` for no verdict.
    ``abstain`` holds the lower-cased verdicts that count as no verdict;
    ``None`` means the specification's default words."""
    if not isinstance(votes, dict) or len(votes) < 2:
        raise ValueError("votes needs two or more judges")
    for judge, cast in votes.items():
        if not isinstance(cast, dict):
            raise ValueError(
                "each judge needs a mapping of test case -> verdict"
            )
        for case, verdict in cast.items():
            if not (verdict is None or isinstance(verdict, str)):
                raise ValueError("verdicts must be strings or None")
            for text in (judge, case, verdict or ""):
                if "\t" in text or "\n" in text:
                    raise ValueError(
                        "judge names, test case names and verdicts may not "
                        "contain tabs or line breaks"
                    )
    words = _SPEC_ABSTAIN_WORDS if abstain is None else abstain

    def silent(verdict: Optional[str]) -> bool:
        return verdict is None or verdict.strip().lower() in words

    cases = sorted(set(t for cast in votes.values() for t in cast))
    if len(cases) < 2:
        raise ValueError("effective judges needs two or more test cases")
    labels = set(v for cast in votes.values() for v in cast.values())
    labels = set(v for v in labels if not silent(v))
    extra = [str(o) for o in (options or []) if not silent(str(o))]
    unknown = sorted(lb for lb in labels if extra and lb not in extra)
    if unknown:
        raise ValueError(
            "verdicts that are not in options: " + ", ".join(unknown[:5])
        )
    labels = sorted(labels | set(extra))
    if not labels:
        raise ValueError("every verdict is missing")
    # One label gets a second, unused one, so every test case has two.
    slots = labels if len(labels) > 1 else [_ADDED_LABEL] + labels
    index = {lb: slots.index(lb, len(slots) - len(labels)) for lb in labels}
    k = len(slots)
    names = sorted(votes)
    rows = [
        [None if silent(votes[j].get(t)) else index[votes[j][t]] for t in cases]
        for j in names
    ]
    seed_text = seed or (
        _SPEC_SEED_PREFIX
        + hashlib.sha256(_seed_material(votes).encode("utf-8")).hexdigest()
    )
    effective = _effective(rows, k)
    baseline = _item_baseline(rows, k, seed_text, draws)
    cells = len(names) * len(cases)
    missing = sum(1 for row in rows for x in row if x is None)
    expected = None
    if gold is not None:
        expected = _expected(names, cases, rows, slots, gold, silent)
    return PanelIndependence(
        judges=names,
        test_cases=len(cases),
        effective_judges=effective,
        item_baseline=baseline,
        reading=_reading(effective, baseline),
        mean_pairwise_agreement=_agreement(rows),
        missing_verdict_rate=missing / cells,
        seed=seed_text,
        expected=expected,
    )


def _seed_material(votes: Dict[str, Dict[str, Optional[str]]]) -> str:
    rows = sorted(
        (judge, case, "" if verdict is None else verdict)
        for judge, cast in votes.items()
        for case, verdict in cast.items()
    )
    return "\n".join("%s\t%s\t%s" % row for row in rows)


def _lsum(values: Iterable[float]) -> float:
    total = 0.0
    for value in values:
        total = total + value
    return total


def _effective(rows: Sequence[Sequence[Optional[int]]], k: int) -> float:
    """Sections 2 and 3. A verdict is the centred one-hot vector of its label
    (1 - 1/k at the label, -1/k elsewhere) and no verdict is k zeros; S is the
    cosine of two judges' vectors and the result is n^2 / sum of S^2."""
    kept = [row for row in rows if any(x is not None for x in row)]
    n = len(kept)
    if n == 0:
        return 0.0
    dots = _dots_counted(kept, k) if k & (k - 1) == 0 else _dots_summed(kept, k)
    norms = [math.sqrt(dots[i, i]) for i in range(n)]
    total = 0.0
    for i in range(n):
        for j in range(n):
            c = dots[min(i, j), max(i, j)] / (norms[i] * norms[j])
            total = total + c * c
    return (n * n) / total


def _dots_summed(
    rows: Sequence[Sequence[Optional[int]]], k: int
) -> Dict[Tuple[int, int], float]:
    """Dot products summed left to right, as the specification fixes. Adding
    a zero product leaves such a sum as it is, so those are skipped, and a
    dot product is the same in both orders, so each is computed once."""
    hi = 1.0 - 1.0 / k
    lo = -1.0 / k
    code = [[hi if u == a else lo for u in range(k)] for a in range(k)]
    products = [
        [[x * y for x, y in zip(code[a], code[b])] for b in range(k)]
        for a in range(k)
    ]
    dots: Dict[Tuple[int, int], float] = {}
    for i in range(len(rows)):
        for j in range(i, len(rows)):
            total = 0.0
            for x, y in zip(rows[i], rows[j]):
                if x is None or y is None:
                    continue
                for p in products[x][y]:
                    total = total + p
            dots[i, j] = total
    return dots


def _dots_counted(
    rows: Sequence[Sequence[Optional[int]]], k: int
) -> Dict[Tuple[int, int], float]:
    """The same dot products when k is a power of two, as pass and fail are.
    Then every product and every partial sum is an exact binary fraction, so
    the left-to-right sum is exact and equals (same * (k - 1) - differ) / k,
    with same and differ counted over the test cases both judges judged."""
    masks = []
    for row in rows:
        by_label = [0] * k
        for t, x in enumerate(row):
            if x is not None:
                by_label[x] |= 1 << t
        answered = 0
        for m in by_label:
            answered |= m
        masks.append((by_label, answered))
    dots: Dict[Tuple[int, int], float] = {}
    for i in range(len(rows)):
        mi, ai = masks[i]
        for j in range(i, len(rows)):
            mj, aj = masks[j]
            both = (ai & aj).bit_count()
            same = 0
            for x, y in zip(mi, mj):
                same += (x & y).bit_count()
            dots[i, j] = (same * (k - 1) - (both - same)) / k
    return dots


def _item_baseline(
    rows: Sequence[Sequence[Optional[int]]], k: int, seed: str, draws: int
) -> BaselineRange:
    """Section 5a: each test case keeps its verdicts, which are dealt out
    among the judges at random, test cases in order, by Fisher-Yates from the
    end. The random words are those of section 5: unsigned 32-bit integers
    from SHA-256(seed + "|item" || 8-byte big-endian counter), four bytes at
    a time, big-endian; below(n) shifts a word right by 32 - max(1, bit length
    of n - 1) and takes the next word while the result is not below n."""
    judges = len(rows)
    columns = [list(column) for column in zip(*rows)]
    # (i, n, shift) for each step of one Fisher-Yates pass: swap i with
    # below(n), n = i + 1, for i from the last position down to 1.
    steps = [
        (i, i + 1, 32 - max(1, i.bit_length()))
        for i in range(judges - 1, 0, -1)
    ]
    key = (seed + "|item").encode("utf-8")
    counter = 0
    words: Tuple[int, ...] = ()
    pos = 0
    values = []
    for _ in range(draws):
        dealt = []
        for column in columns:
            column = list(column)
            for i, n, shift in steps:
                while True:
                    if pos == len(words):
                        words = struct.unpack(
                            ">8I",
                            hashlib.sha256(
                                key + counter.to_bytes(8, "big")
                            ).digest(),
                        )
                        counter += 1
                        pos = 0
                    r = words[pos] >> shift
                    pos += 1
                    if r < n:
                        break
                column[i], column[r] = column[r], column[i]
            dealt.append(column)
        values.append(_effective(list(zip(*dealt)), k))
    values.sort()
    return BaselineRange(
        mean=_lsum(values) / draws,
        p2_5=values[int(0.025 * draws)],
        p97_5=values[max(0, int(0.975 * draws) - 1)],
        draws=draws,
    )


def _agreement(rows: Sequence[Sequence[Optional[int]]]) -> float:
    """Section 4: per pair, the share of the test cases both judged on which
    they agree; the mean over the pairs that judged any test case together."""
    rates = []
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            both = same = 0
            for x, y in zip(rows[a], rows[b]):
                if x is None or y is None:
                    continue
                both += 1
                if x == y:
                    same += 1
            if both:
                rates.append(same / both)
    return _lsum(rates) / len(rates) if rates else 0.0


def _outcomes(
    rows: Sequence[Sequence[Optional[int]]], k: int
) -> List[Union[int, str]]:
    """Section 6: the label with the most verdicts, ``"split"`` on a tie, or
    ``"abstain"`` when more judges gave no verdict than chose the top label."""
    out: List[Union[int, str]] = []
    for t in range(len(rows[0])):
        counts = [0] * k
        missing = 0
        for row in rows:
            if row[t] is None:
                missing += 1
            else:
                counts[row[t]] += 1
        top = max(counts)
        leaders = [a for a in range(k) if counts[a] == top and top > 0]
        if not leaders or missing > top:
            out.append("abstain")
        elif len(leaders) > 1 or missing == top:
            out.append("split")
        else:
            out.append(leaders[0])
    return out


def _expected(
    names: List[str],
    cases: List[str],
    rows: Sequence[Sequence[Optional[int]]],
    slots: List[str],
    gold: Dict[str, Optional[str]],
    silent,
) -> ExpectedVerdictResult:
    """Sections 6a and 6b."""
    if not isinstance(gold, dict):
        raise ValueError("expected verdicts must map test case -> verdict")
    for case, value in gold.items():
        if not (value is None or isinstance(value, str)):
            raise ValueError("expected verdicts must be strings or None")
    known = set(cases)
    unknown = sorted(c for c in gold if c not in known)
    if unknown:
        raise ValueError(
            "expected verdicts for test cases that are not in the panel: "
            + ", ".join(unknown[:5])
        )
    graded = [
        t for t, case in enumerate(cases) if not silent(gold.get(case, None))
    ]
    if not graded:
        raise ValueError("no test case has a usable expected verdict")
    k = len(slots)
    outcome = _outcomes(rows, k)
    errors = [
        [
            (
                None
                if row[t] is None
                else (0 if slots[row[t]] == gold[cases[t]] else 1)
            )
            for t in graded
        ]
        for row in rows
    ]
    accuracy: Dict[str, Optional[float]] = {}
    values = []
    for name, row in zip(names, errors):
        answered = [x for x in row if x is not None]
        if answered:
            a = sum(1 for x in answered if x == 0) / len(answered)
            accuracy[name] = a
            values.append(a)
        else:
            accuracy[name] = None
    phis = []
    possible = 0
    for a in range(len(errors)):
        for b in range(a + 1, len(errors)):
            n11 = n10 = n01 = n00 = 0
            for x, y in zip(errors[a], errors[b]):
                if x is None or y is None:
                    continue
                if x and y:
                    n11 += 1
                elif x:
                    n10 += 1
                elif y:
                    n01 += 1
                else:
                    n00 += 1
            if n11 + n10 + n01 + n00:
                possible += 1
            den = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
            if den:
                phis.append((n11 * n00 - n10 * n01) / math.sqrt(den))
    judges = len(names)
    mean_phi = _lsum(phis) / len(phis) if phis else None
    kish = None
    if mean_phi is not None and 1 + (judges - 1) * mean_phi > 0:
        kish = judges / (1 + (judges - 1) * mean_phi)
    joint = wrong = 0
    for col in zip(*errors):
        given = [x for x in col if x is not None]
        if len(given) >= 2:
            joint += 1
            if all(x == 1 for x in given):
                wrong += 1

    def right(o: Union[int, str], expected: str) -> bool:
        # Only a label can be right. Section 6a compares the outcome's text,
        # so a label literally named "split" or "abstain" would let a tie or
        # a missing majority count as right; no published vector has one.
        return isinstance(o, int) and slots[o] == expected

    return ExpectedVerdictResult(
        test_cases=len(graded),
        accuracy=accuracy,
        best_single_accuracy=max(values) if values else None,
        majority_accuracy=sum(
            1 for t in graded if right(outcome[t], gold[cases[t]])
        )
        / len(graded),
        split_test_cases=sum(1 for t in graded if outcome[t] == "split"),
        mean_error_phi=mean_phi,
        pairs_used=len(phis),
        pairs_possible=possible,
        kish_effective_judges=kish,
        # Section 6b compares the number as published, at three decimals.
        kish_above_judges=kish is not None and float(_fmt(kish)) > judges,
        joint_test_cases=joint,
        all_wrong=wrong,
        all_wrong_share=wrong / joint if joint else None,
    )


def _reading(effective: float, baseline: BaselineRange) -> str:
    if effective == 0:
        return "none"
    e = float(_fmt(effective))
    if e < float(_fmt(baseline.p2_5)):
        return "below"
    if e <= float(_fmt(baseline.p97_5)):
        return "within"
    return "above"


def _fmt(x: Optional[float]) -> str:
    """Three decimals, as the specification publishes every number."""
    return "n/a" if x is None else "%.3f" % x
