"""Deterministic extraction, resolution, caching, and scoring for scientific citations.

Verifies DOIs and bibliographic entries (BibTeX blocks, bare DOIs, or structured
citation records) against Crossref and OpenAlex using only the standard library
and ``requests``, with an optional atomic on-disk JSON cache supporting negative
TTL and offline replay.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)
import unicodedata
from urllib.parse import quote

import requests

from deepeval.metrics.community.scientific_citation.schema import (
    BibliographicRecord,
    CitationCheckResult,
    CitationEntry,
    CitationFieldScores,
    CitationStatus,
)

USER_AGENT = "deepeval-scientific-citation/1.0 (+https://github.com/confident-ai/deepeval)"
DEFAULT_TITLE_OK = 0.90
DEFAULT_TITLE_FOUND = 0.75
DEFAULT_NEGATIVE_TTL_DAYS = 30.0
DEFAULT_TIMEOUT = 15.0

# Matches standard DOIs, including LaTeX-escaped special characters (\_, \%, \&, \#),
# while stopping before Markdown link boundaries `](` so `[10.x/y](https://doi.org/10.x/y)`
# yields two clean DOI tokens instead of merging the label and URL.
DOI_RE = re.compile(r'10\.\d{4,9}/(?:(?!\]\()[^\s"{}\\]|\\[_%&#])+')
FENCED_CODE_RE = re.compile(r"(```[^\n]*\n.*?```|~~~[^\n]*\n.*?~~~)", re.S)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
BIBTEX_START_RE = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s{}]+)\s*,")

# Common LaTeX accent commands mapped to Unicode combining marks / characters.
_LATEX_ACCENT_COMBINING = {
    "'": "\u0301",
    "`": "\u0300",
    "^": "\u0302",
    '"': "\u0308",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "u": "\u0306",
    "v": "\u030c",
    "H": "\u030b",
    "c": "\u0327",
    "r": "\u030a",
}
_LATEX_SPECIAL = {
    r"\ss": "ss",
    r"\ae": "ae",
    r"\AE": "AE",
    r"\oe": "oe",
    r"\OE": "OE",
    r"\o": "o",
    r"\O": "O",
    r"\l": "l",
    r"\L": "L",
    r"\aa": "a",
    r"\AA": "A",
}
_LATEX_ACCENT_RE = re.compile(
    r"\\(['`^\"~=.uvHcr])(?:\{([a-zA-Z])\}|([a-zA-Z]))"
)


class NotCachedError(Exception):
    """Raised in offline mode when a lookup entry is absent or unreadable."""


class LookupFailedError(Exception):
    """Raised when an upstream bibliographic service fails transiently."""


class ReferenceResolver(Protocol):
    """Pluggable bibliographic lookup interface for testing or custom catalogs."""

    def by_doi(
        self, doi: str, notes: List[str]
    ) -> Optional[BibliographicRecord]: ...

    def by_title(
        self, title: str, notes: List[str]
    ) -> List[BibliographicRecord]: ...


# ---------------------------------------------------------------------------
# Text normalization & extraction
# ---------------------------------------------------------------------------


def clean_doi(text: str) -> str:
    """Return the first DOI in ``text``, lower-cased, unescaped, and trimmed."""
    match = DOI_RE.search(text or "")
    if not match:
        return ""
    doi = re.sub(r"\\([_%&#])", r"\1", match.group())
    while True:
        before = doi
        doi = doi.rstrip(".,;:`*'\"~")
        for open_ch, close_ch in ("()", "[]", "<>"):
            if doi.endswith(close_ch) and doi.count(close_ch) > doi.count(
                open_ch
            ):
                doi = doi[:-1]
        if doi == before:
            return doi.lower()


def _clean_latex(text: str) -> str:
    """Convert common LaTeX diacritics and strip grouping braces without extra deps."""
    if not text:
        return ""
    out = text
    for cmd, repl in _LATEX_SPECIAL.items():
        out = re.sub(re.escape(cmd) + r"(?![a-zA-Z])", repl, out)

    def _accent_sub(m: re.Match[str]) -> str:
        cmd, braced, bare = m.group(1), m.group(2), m.group(3)
        letter = braced or bare or ""
        return unicodedata.normalize(
            "NFC", letter + _LATEX_ACCENT_COMBINING[cmd]
        )

    out = _LATEX_ACCENT_RE.sub(_accent_sub, out)
    out = re.sub(r"\\([_%&#$])", r"\1", out)
    out = re.sub(r"\\[a-zA-Z]+\*?", " ", out)
    out = out.replace("{", "").replace("}", "")
    return " ".join(out.split())


def _strip_accents(text: str) -> str:
    decomposed = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    return unicodedata.normalize("NFKC", decomposed)


def normalize_title(text: str) -> str:
    cleaned = _strip_accents(_clean_latex(text)).casefold()
    cleaned = re.sub(r"[^\w]+", " ", cleaned, flags=re.UNICODE).replace(
        "_", " "
    )
    return " ".join(cleaned.split())


def title_similarity(cited: str, record: str) -> float:
    a, b = normalize_title(cited), normalize_title(record)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return round(SequenceMatcher(None, a, b).ratio(), 3)


def _name_parts(raw: str) -> Tuple[str, List[str]]:
    """Extract ``(surname, given_tokens)`` from ``'First Last'`` or ``'Last, First'``."""
    text = _strip_accents(_clean_latex(raw)).casefold().strip()
    if "," in text:
        last, rest = text.split(",", 1)
        last_toks = re.findall(r"[^\W\d_]+", last, flags=re.UNICODE)
        given_toks = re.findall(r"[^\W\d_]+", rest, flags=re.UNICODE)
        surname = last_toks[-1] if last_toks else ""
        return surname, given_toks
    toks = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)
    if not toks:
        return "", []
    if len(toks) == 1:
        return toks[0], []
    return toks[-1], toks[:-1]


def is_name_match(cited: str, record: str) -> bool:
    """Match surnames cleanly and require compatible given names or initials."""
    s1, g1 = _name_parts(cited)
    s2, g2 = _name_parts(record)
    if not s1 or not s2:
        return False
    if s1 != s2 and SequenceMatcher(None, s1, s2).ratio() < 0.88:
        return False
    if not g1 or not g2:
        return True
    first1, first2 = g1[0], g2[0]
    if len(first1) == 1 or len(first2) == 1:
        return first1[0] == first2[0]
    return (
        first1 == first2
        or SequenceMatcher(None, first1, first2).ratio() >= 0.85
    )


def _extract_bibtex_fields(body: str) -> Dict[str, str]:
    """Parse ``field = {value}`` / ``field = "value"`` / bare numbers from a BibTeX body."""
    fields: Dict[str, str] = {}
    i, n = 0, len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        key_start = i
        while i < n and (body[i].isalnum() or body[i] in "_-"):
            i += 1
        key = body[key_start:i].lower()
        while i < n and body[i] in " \t\r\n":
            i += 1
        if not key or i >= n or body[i] != "=":
            while i < n and body[i] != ",":
                i += 1
            continue
        i += 1
        while i < n and body[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if body[i] == "{":
            depth = 1
            i += 1
            val_start = i
            while i < n and depth > 0:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                i += 1
            val = body[val_start : i - 1]
        elif body[i] == '"':
            i += 1
            val_start = i
            depth = 0
            while i < n:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}" and depth > 0:
                    depth -= 1
                elif body[i] == '"' and depth == 0 and body[i - 1] != "\\":
                    break
                i += 1
            val = body[val_start:i]
            if i < n and body[i] == '"':
                i += 1
        else:
            val_start = i
            while i < n and body[i] not in ",\r\n}":
                i += 1
            val = body[val_start:i].strip()
        fields[key] = val.strip()
    return fields


def extract_bibtex_entries(text: str) -> List[CitationEntry]:
    """Extract BibTeX entries from free text or fenced BibTeX code blocks."""
    entries: List[CitationEntry] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = BIBTEX_START_RE.search(text, pos)
        if not match:
            break
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        if entry_type in ("comment", "preamble", "string"):
            pos = match.end()
            continue
        depth = 1
        i = match.end()
        while i < n and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[match.end() : i - 1 if depth == 0 else i]
        pos = i
        fields = _extract_bibtex_fields(body)
        authors_raw = fields.get("author") or fields.get("editor") or ""
        first_author = (
            _clean_latex(re.split(r"\s+and\s+", authors_raw, maxsplit=1)[0])
            if authors_raw
            else ""
        )
        year_match = re.search(
            r"\b((?:1[89]|20)\d{2})\b",
            fields.get("year") or fields.get("date") or "",
        )
        doi = clean_doi(fields.get("doi") or fields.get("url") or "")
        title = _clean_latex(fields.get("title", ""))
        if not doi and not title:
            continue
        entries.append(
            CitationEntry(
                key=key,
                doi=doi,
                title=title,
                first_author=first_author,
                year=int(year_match.group(1)) if year_match else None,
            )
        )
    return entries


def _strip_non_bibtex_code(text: str) -> str:
    """Remove inline/fenced code spans unless a fenced block contains BibTeX."""

    def _keep_or_blank(m: re.Match[str]) -> str:
        block = m.group(0)
        return block if BIBTEX_START_RE.search(block) else " "

    cleaned = FENCED_CODE_RE.sub(_keep_or_blank, text)
    return INLINE_CODE_RE.sub(" ", cleaned)


def _normalize_author(raw: str) -> str:
    return " ".join(
        re.findall(
            r"[^\W\d_]+",
            _strip_accents(_clean_latex(raw)).casefold(),
            flags=re.UNICODE,
        )
    )


def _entries_compatible(a: CitationEntry, b: CitationEntry) -> bool:
    """Return True when two entries for the same DOI have no conflicting metadata."""
    if (
        a.title
        and b.title
        and normalize_title(a.title) != normalize_title(b.title)
    ):
        return False
    if (
        a.first_author
        and b.first_author
        and _normalize_author(a.first_author)
        != _normalize_author(b.first_author)
    ):
        return False
    if a.year is not None and b.year is not None and a.year != b.year:
        return False
    return True


def _merge_entry(target: CitationEntry, incoming: CitationEntry) -> None:
    """Merge non-conflicting richer fields from ``incoming`` into ``target``."""
    if incoming.title and not target.title:
        target.title = incoming.title
    if incoming.first_author and not target.first_author:
        target.first_author = incoming.first_author
    if incoming.year is not None and target.year is None:
        target.year = incoming.year
    if (
        target.key == target.doi
        and incoming.key
        and incoming.key != incoming.doi
    ):
        target.key = incoming.key


def extract_citations(
    text: str,
    structured_citations: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[CitationEntry]:
    """Collect citation entries from BibTeX, bare DOIs, and metadata.

    Repeated references to the same DOI are merged when compatible (so a bare
    DOI never hides BibTeX metadata), and kept as separate entries when their
    claimed title, author, or year conflict (so every conflicting claim is
    checked independently).
    """
    entries: List[CitationEntry] = []
    entries_by_doi: Dict[str, List[CitationEntry]] = {}
    seen_title_keys: set[Tuple[str, str, Optional[int]]] = set()

    def _add(entry: CitationEntry) -> None:
        if entry.doi:
            existing_list = entries_by_doi.setdefault(entry.doi, [])
            for existing in existing_list:
                if _entries_compatible(existing, entry):
                    _merge_entry(existing, entry)
                    return
            existing_list.append(entry)
            entries.append(entry)
            return
        sig = (
            normalize_title(entry.title),
            _normalize_author(entry.first_author),
            entry.year,
        )
        if sig in seen_title_keys:
            return
        seen_title_keys.add(sig)
        entries.append(entry)

    # 1. Explicit structured citations from additional_metadata["citations"].
    for idx, raw in enumerate(structured_citations or (), 1):
        if not isinstance(raw, dict):
            continue
        doi = clean_doi(str(raw.get("doi") or ""))
        title = _clean_latex(str(raw.get("title") or ""))
        author = _clean_latex(
            str(raw.get("first_author") or raw.get("author") or "")
        )
        year_val = raw.get("year")
        year: Optional[int] = None
        if isinstance(year_val, int):
            year = year_val
        elif isinstance(year_val, str) and re.fullmatch(
            r"\d{4}", year_val.strip()
        ):
            year = int(year_val.strip())
        key = str(raw.get("key") or doi or title[:40] or f"citation_{idx}")
        if doi or title:
            _add(
                CitationEntry(
                    key=key,
                    doi=doi,
                    title=title,
                    first_author=author,
                    year=year,
                )
            )

    # 2. BibTeX blocks (inside or outside fenced markdown blocks).
    for entry in extract_bibtex_entries(text or ""):
        _add(entry)

    # 3. Bare DOIs / doi.org links outside non-BibTeX code spans.
    scan_text = _strip_non_bibtex_code(text or "")
    for match in DOI_RE.finditer(scan_text):
        doi = clean_doi(match.group())
        if doi:
            _add(CitationEntry(key=doi, doi=doi))

    return entries


# ---------------------------------------------------------------------------
# Cache & HTTP clients (Crossref + OpenAlex)
# ---------------------------------------------------------------------------


def _valid_cached_payload(method: str, payload: Any) -> bool:
    def _is_rec(item: Any) -> bool:
        return (
            isinstance(item, dict)
            and all(
                isinstance(item.get(k), str)
                for k in ("source", "doi", "title", "first_author")
            )
            and isinstance(item.get("years"), list)
            and all(type(y) is int for y in item["years"])
        )

    if method == "search":
        return isinstance(payload, list) and all(_is_rec(x) for x in payload)
    return payload is None or _is_rec(payload)


class LookupCache:
    """Atomic JSON cache with negative TTL and optional in-memory-only mode.

    Positive records never expire; negative (``None`` / ``[]``) records expire
    after ``negative_ttl`` when online so newly registered DOIs are re-checked,
    while ``offline=True`` replays cached negatives deterministically.
    """

    def __init__(
        self,
        root: Optional[Path] = None,
        *,
        offline: bool = False,
        negative_ttl: timedelta = timedelta(days=DEFAULT_NEGATIVE_TTL_DAYS),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.root = Path(root) if root is not None else None
        self.offline = offline
        self.negative_ttl = negative_ttl
        self.clock = clock
        self._memory: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def _read_disk(
        self, service: str, method: str, name: str
    ) -> Optional[Dict[str, Any]]:
        if self.root is None:
            return None
        path = self.root / service / f"{name}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not (
                isinstance(record, dict)
                and "response" in record
                and _valid_cached_payload(method, record["response"])
            ):
                raise ValueError("unexpected cache shape")
            return record
        except FileNotFoundError:
            return None
        except ValueError:
            if self.offline:
                raise NotCachedError(f"{service}: unreadable cache file {path}")
            return None

    def _write_disk(
        self, service: str, name: str, record: Dict[str, Any]
    ) -> None:
        if self.root is None:
            return
        path = self.root / service / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=path.parent, prefix=f".{name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def get(
        self,
        service: str,
        method: str,
        query: str,
        fetch: Callable[[], Any],
    ) -> Any:
        name = hashlib.sha256(f"{method}|{query}".encode("utf-8")).hexdigest()[
            :32
        ]
        mem_key = (service, method, name)
        record = self._memory.get(mem_key)
        if record is None:
            record = self._read_disk(service, method, name)
            if record is not None:
                self._memory[mem_key] = record

        if record is not None and not self.offline and not record["response"]:
            try:
                fetched_at = datetime.fromisoformat(record["fetched_at"])
                age = self.clock() - fetched_at
                if not timedelta(0) <= age < self.negative_ttl:
                    record = None
            except (KeyError, TypeError, ValueError):
                record = None

        if record is not None:
            return record["response"]
        if self.offline:
            raise NotCachedError(f"{service}: not in cache")

        try:
            response = fetch()
        except LookupFailedError as exc:
            raise LookupFailedError(
                f"{service}: lookup failed ({exc})"
            ) from exc
        except Exception as exc:
            raise LookupFailedError(
                f"{service}: lookup failed ({type(exc).__name__}: {exc})"
            ) from exc

        if not _valid_cached_payload(method, response):
            raise LookupFailedError(
                f"{service}: lookup failed (unexpected record shape)"
            )

        record = {
            "service": service,
            "method": method,
            "query": query,
            "fetched_at": self.clock().isoformat(timespec="seconds"),
            "response": response,
        }
        self._memory[mem_key] = record
        self._write_disk(service, name, record)
        return response


def _retry_delay(headers: Any, attempt: int) -> float:
    raw = headers.get("Retry-After") if headers else None
    if raw is not None:
        try:
            return min(max(float(raw), 0.0), 5.0)
        except (TypeError, ValueError):
            pass
    return min(0.5 * (2**attempt), 2.0)


def _http_get_json(
    url: str,
    *,
    headers: Dict[str, str],
    params: Optional[Dict[str, Any]] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Tuple[int, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            resp = requests.get(
                url, headers=headers, params=params, timeout=timeout
            )
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.25)
                continue
            raise LookupFailedError("network error") from exc
        if resp.status_code == 404:
            return 404, None
        if resp.status_code in (429, 500, 502, 503, 504):
            if attempt == 0:
                time.sleep(_retry_delay(resp.headers, attempt))
                continue
            raise LookupFailedError(f"HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise LookupFailedError(f"HTTP {resp.status_code}")
        try:
            return resp.status_code, resp.json()
        except Exception as exc:
            raise LookupFailedError(f"invalid JSON: {exc}") from exc
    raise LookupFailedError("network error") from last_exc


def _normalize_crossref(work: Dict[str, Any]) -> Dict[str, Any]:
    title = work.get("title") or ""
    author = (work.get("author") or [{}])[0]
    years = set()
    for field in ("published-print", "published-online", "published", "issued"):
        parts = (work.get(field) or {}).get("date-parts") or [[None]]
        if parts and parts[0] and isinstance(parts[0][0], int):
            years.add(parts[0][0])
    full_name = " ".join(
        part for part in (author.get("given"), author.get("family")) if part
    )
    return {
        "source": "crossref",
        "doi": (work.get("DOI") or "").lower(),
        "title": title[0] if isinstance(title, list) and title else str(title),
        "first_author": full_name or str(author.get("name") or ""),
        "years": sorted(years),
    }


def _normalize_openalex(work: Dict[str, Any]) -> Dict[str, Any]:
    authors = work.get("authorships") or []
    first_author = ""
    if authors and isinstance(authors[0], dict):
        first_author = str(
            (authors[0].get("author") or {}).get("display_name") or ""
        )
    pub_year = work.get("publication_year")
    return {
        "source": "openalex",
        "doi": str(work.get("doi") or "")
        .lower()
        .removeprefix("https://doi.org/"),
        "title": str(work.get("title") or work.get("display_name") or ""),
        "first_author": first_author,
        "years": [pub_year] if type(pub_year) is int else [],
    }


class CrossrefOpenAlexResolver:
    """Resolve DOIs and paper titles against Crossref with OpenAlex fallback."""

    def __init__(
        self,
        cache: Optional[LookupCache] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        user_agent: str = USER_AGENT,
    ):
        self.cache = cache or LookupCache()
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}

    def _crossref_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        status, data = _http_get_json(
            f"https://api.crossref.org/works/{quote(doi, safe='')}",
            headers=self.headers,
            timeout=self.timeout,
        )
        if status == 404:
            return None
        if not isinstance(data, dict) or not isinstance(
            data.get("message"), dict
        ):
            raise ValueError("Crossref reply had no message object")
        msg = data["message"]
        if not msg:
            raise ValueError("Crossref reply had empty message object")
        return _normalize_crossref(msg)

    def _crossref_search(self, title: str) -> List[Dict[str, Any]]:
        status, data = _http_get_json(
            "https://api.crossref.org/works",
            headers=self.headers,
            params={"query.title": title, "rows": 5},
            timeout=self.timeout,
        )
        if status == 404:
            return []
        if not isinstance(data, dict) or not isinstance(
            data.get("message"), dict
        ):
            raise ValueError("Crossref search reply had no message object")
        items = data["message"].get("items")
        if not isinstance(items, list):
            raise ValueError("Crossref search reply had no items list")
        return [_normalize_crossref(w) for w in items if isinstance(w, dict)]

    def _openalex_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        status, data = _http_get_json(
            f"https://api.openalex.org/works/https://doi.org/{quote(doi, safe='')}",
            headers=self.headers,
            timeout=self.timeout,
        )
        if status == 404:
            return None
        if not isinstance(data, dict) or not (
            data.get("id")
            or data.get("doi")
            or data.get("title")
            or data.get("display_name")
        ):
            raise ValueError("OpenAlex reply had no work record")
        return _normalize_openalex(data)

    def _openalex_search(self, title: str) -> List[Dict[str, Any]]:
        status, data = _http_get_json(
            "https://api.openalex.org/works",
            headers=self.headers,
            params={"search": title, "per-page": 5},
            timeout=self.timeout,
        )
        if status == 404:
            return []
        if not isinstance(data, dict) or not isinstance(
            data.get("results"), list
        ):
            raise ValueError("OpenAlex search reply had no results list")
        return [
            _normalize_openalex(w)
            for w in data["results"]
            if isinstance(w, dict)
        ]

    def by_doi(
        self, doi: str, notes: List[str]
    ) -> Optional[BibliographicRecord]:
        for service, fn in (
            ("crossref", self._crossref_doi),
            ("openalex", self._openalex_doi),
        ):
            try:
                raw = self.cache.get(service, "doi", doi, lambda fn=fn: fn(doi))
            except (NotCachedError, LookupFailedError) as exc:
                notes.append(str(exc))
                continue
            if raw:
                return BibliographicRecord(**raw)
        return None

    def by_title(
        self, title: str, notes: List[str]
    ) -> List[BibliographicRecord]:
        found: List[BibliographicRecord] = []
        for service, fn in (
            ("crossref", self._crossref_search),
            ("openalex", self._openalex_search),
        ):
            try:
                raw_list = self.cache.get(
                    service, "search", title, lambda fn=fn: fn(title)
                )
            except (NotCachedError, LookupFailedError) as exc:
                notes.append(str(exc))
                continue
            found.extend(BibliographicRecord(**item) for item in raw_list)
        return found


# ---------------------------------------------------------------------------
# Entry scoring
# ---------------------------------------------------------------------------


def score_citation_fields(
    entry: CitationEntry,
    record: BibliographicRecord,
    *,
    title_threshold: float = DEFAULT_TITLE_OK,
) -> Tuple[CitationFieldScores, List[str], List[str]]:
    title_sim = (
        title_similarity(entry.title, record.title)
        if entry.title and record.title
        else None
    )
    author_ok = (
        is_name_match(entry.first_author, record.first_author)
        if entry.first_author and record.first_author
        else None
    )
    year_ok = (
        entry.year in record.years
        if entry.year is not None and record.years
        else None
    )
    scores = CitationFieldScores(
        title=title_sim,
        first_author=author_ok,
        year=year_ok,
    )
    mismatches: List[str] = []
    unchecked: List[str] = []
    if entry.title and not record.title:
        unchecked.append("title")
    elif title_sim is not None and title_sim < title_threshold:
        mismatches.append(
            f"title differs ({title_sim:.2f}); record: {record.title!r}"
        )
    if entry.first_author and not record.first_author:
        unchecked.append("first_author")
    elif author_ok is False:
        mismatches.append(
            f"first author differs; record: {record.first_author!r}"
        )
    if entry.year is not None and not record.years:
        unchecked.append("year")
    elif year_ok is False:
        mismatches.append(
            f"year differs; record: {', '.join(map(str, record.years))}"
        )
    return scores, mismatches, unchecked


def _verdict_for_record(
    mismatches: List[str], unchecked: List[str], notes: List[str]
) -> CitationStatus:
    notes.extend(mismatches)
    if unchecked:
        notes.append(
            "could not verify supplied field(s) missing from record: "
            + ", ".join(unchecked)
        )
    if mismatches:
        return CitationStatus.MISMATCH
    if unchecked:
        return CitationStatus.UNVERIFIED
    return CitationStatus.VERIFIED


def verify_citation(
    entry: CitationEntry,
    resolver: ReferenceResolver,
    *,
    title_threshold: float = DEFAULT_TITLE_OK,
    title_found_threshold: float = DEFAULT_TITLE_FOUND,
) -> CitationCheckResult:
    notes: List[str] = []
    doi_confirmed_missing = False

    if entry.doi:
        rec = resolver.by_doi(entry.doi, notes)
        if rec is not None:
            scores, mismatches, unchecked = score_citation_fields(
                entry, rec, title_threshold=title_threshold
            )
            status = _verdict_for_record(mismatches, unchecked, notes)
            return CitationCheckResult(
                key=entry.key,
                status=status,
                doi=entry.doi,
                title=entry.title or None,
                matched=rec,
                scores=scores,
                notes=notes,
            )
        if notes:
            return CitationCheckResult(
                key=entry.key,
                status=CitationStatus.UNVERIFIED,
                doi=entry.doi,
                title=entry.title or None,
                notes=notes,
            )
        doi_confirmed_missing = True
        notes.append("DOI not found in Crossref or OpenAlex")

    if not entry.title:
        if not entry.doi:
            notes.append("no DOI or title to look up")
        return CitationCheckResult(
            key=entry.key,
            status=CitationStatus.NOT_FOUND,
            doi=entry.doi or None,
            title=None,
            notes=notes,
        )

    prior_notes = len(notes)
    candidates = resolver.by_title(entry.title, notes)
    unanswered = len(notes) > prior_notes

    def _candidate_rank(r: BibliographicRecord):
        sim = title_similarity(entry.title, r.title)
        _, mismatches, unchecked = score_citation_fields(
            entry, r, title_threshold=title_threshold
        )
        return (
            min(sim, title_threshold),
            -len(mismatches),
            -len(unchecked),
            sim,
        )

    best = max(candidates, default=None, key=_candidate_rank)
    if (
        best is None
        or title_similarity(entry.title, best.title) < title_found_threshold
    ):
        notes.append("no record with a matching title")
        # Preserve a confirmed-missing DOI verdict even if the fallback title
        # search encountered a transient lookup failure.
        status = (
            CitationStatus.NOT_FOUND
            if doi_confirmed_missing
            else (
                CitationStatus.UNVERIFIED
                if unanswered
                else CitationStatus.NOT_FOUND
            )
        )
        return CitationCheckResult(
            key=entry.key,
            status=status,
            doi=entry.doi or None,
            title=entry.title,
            notes=notes,
        )

    scores, mismatches, unchecked = score_citation_fields(
        entry, best, title_threshold=title_threshold
    )
    if entry.doi:
        mismatches.insert(
            0,
            f"cited DOI does not resolve; title matches DOI {best.doi or '(none)'}",
        )
    status = _verdict_for_record(mismatches, unchecked, notes)
    return CitationCheckResult(
        key=entry.key,
        status=status,
        doi=entry.doi or None,
        title=entry.title,
        matched=best,
        scores=scores,
        notes=notes,
    )
