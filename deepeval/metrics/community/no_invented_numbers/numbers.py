"""Deterministic check: every number in an answer must come from the sources.

No AI judge. A number in the answer passes if the same value appears in the
sources (or in the question). Anything else is reported as unsupported, with
its position, so an auditor can see exactly which figure was invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 1,234.5 | 1 234,5 | 12.5 | 0.04 | 6.41 | 1e-3 | 34%
_NUM = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:[ ,  ]\d{3})+|\d+)(?:[.,]\d+)?(?:[eE][-+]?\d+)?(?![\w])"
)

ABSTAIN_PATTERNS = (
    r"not enough (data|information)",
    r"insufficient (data|information)",
    r"(is|are) (missing|not (given|provided|stated|specified))",
    r"cannot (be )?(determine|decide|calculate|computed?)",
    r"need(s)? (data|the|more)",
)
_ABSTAIN = re.compile("|".join(ABSTAIN_PATTERNS), re.I)


def _to_float(tok: str) -> float | None:
    t = tok.replace(" ", "").replace(" ", "").replace(" ", "")
    # thousands separator "," followed by 3 digits and no further decimal comma
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    elif "," in t and "." not in t:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def numbers(text: str) -> list[tuple[float, str, int]]:
    out = []
    for m in _NUM.finditer(text or ""):
        v = _to_float(m.group(0))
        if v is not None:
            out.append((v, m.group(0), m.start()))
    return out


def _same(a: float, b: float, rel: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b))


@dataclass
class Report:
    passed: bool
    abstained: bool
    supported: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        n = len(self.supported) + len(self.unsupported)
        return 1.0 if n == 0 else len(self.supported) / n


def check(
    answer: str,
    sources: list[str] | str,
    question: str = "",
    ignore: tuple[float, ...] = (),
    rel_tol: float = 0.0,
) -> Report:
    """Return which numbers in `answer` are backed by `sources` or `question`."""
    if isinstance(sources, str):
        sources = [sources]
    pool = [v for s in list(sources) + [question] for v, _, _ in numbers(s)]
    rep = Report(passed=True, abstained=bool(_ABSTAIN.search(answer or "")))
    for v, raw, _ in numbers(answer):
        if v in ignore or any(_same(v, p, rel_tol) for p in pool):
            rep.supported.append(raw)
        else:
            rep.unsupported.append(raw)
    rep.passed = not rep.unsupported
    return rep
