"""Deterministic unit tests for ScientificCitationMetric.

All tests run offline without API keys using a fake ReferenceResolver and
temporary on-disk caches.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from deepeval.metrics.community import ScientificCitationMetric
from deepeval.metrics.community.scientific_citation.resolver import (
    LookupCache,
    LookupFailedError,
    NotCachedError,
    clean_doi,
    extract_bibtex_entries,
    extract_citations,
    is_name_match,
    title_similarity,
)
from deepeval.metrics.community.scientific_citation.schema import (
    BibliographicRecord,
    CitationStatus,
)
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    describe_evaluator,
)
from deepeval.test_case import LLMTestCase


class FakeResolver:
    """In-memory bibliographic resolver for deterministic tests."""

    def __init__(
        self,
        *,
        by_doi: Optional[Dict[str, BibliographicRecord]] = None,
        by_title: Optional[Dict[str, List[BibliographicRecord]]] = None,
        failing_dois: Optional[set[str]] = None,
        failing_titles: Optional[set[str]] = None,
    ):
        self._by_doi = {k.lower(): v for k, v in (by_doi or {}).items()}
        self._by_title = by_title or {}
        self._failing_dois = {d.lower() for d in (failing_dois or set())}
        self._failing_titles = failing_titles or set()

    def by_doi(
        self, doi: str, notes: List[str]
    ) -> Optional[BibliographicRecord]:
        key = doi.lower()
        if key in self._failing_dois:
            notes.append("crossref: lookup failed (HTTP 503)")
            return None
        return self._by_doi.get(key)

    def by_title(
        self, title: str, notes: List[str]
    ) -> List[BibliographicRecord]:
        if title in self._failing_titles:
            notes.append("crossref: lookup failed (network error)")
            return []
        return list(self._by_title.get(title, []))


LECUN_RECORD = BibliographicRecord(
    source="crossref",
    doi="10.1038/nature14539",
    title="Deep learning",
    first_author="Yann LeCun",
    years=[2015],
)

SILVER_RECORD = BibliographicRecord(
    source="crossref",
    doi="10.1038/nature16961",
    title="Mastering the game of Go with deep neural networks and tree search",
    first_author="David Silver",
    years=[2016],
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://doi.org/10.1038/Nature14539.", "10.1038/nature14539"),
        ("(10.1109/CVPR.2016.90).", "10.1109/cvpr.2016.90"),
        (
            r"10.1000/foo\_bar\%20",
            "10.1000/foo_bar%20",
        ),
        (
            "10.1002/(SICI)1097-0258(1999)18:1<1::AID-SIM>3.0.CO;2-Z)",
            "10.1002/(sici)1097-0258(1999)18:1<1::aid-sim>3.0.co;2-z",
        ),
        ("no doi in this string", ""),
    ],
)
def test_clean_doi_handles_punctuation_escapes_and_balanced_brackets(
    raw: str, expected: str
):
    assert clean_doi(raw) == expected


def test_latex_accent_title_and_author_matching():
    assert (
        title_similarity(
            r"Schr{\"o}dinger's {R{\'e}nyi} Entropy",
            "Schrödinger's Rényi Entropy",
        )
        == 1.0
    )
    assert is_name_match("LeCun, Y.", "Yann LeCun") is True
    assert is_name_match("LeCun, Yann", "Geoffrey Hinton") is False
    assert is_name_match("Y. LeCun", "Geoffrey LeCun") is False


def test_extract_bibtex_and_ignore_non_bibtex_code_blocks():
    output = """
    See the paper at https://doi.org/10.1038/nature14539.

    ```python
    example_fake_doi = "10.9999/should-be-ignored"
    ```

    ```bibtex
    @article{silver2016,
      title = {{Mastering the game of Go with deep neural networks and tree search}},
      author = {Silver, David and Huang, Aja},
      year = {2016},
      doi = {10.1038/nature16961},
    }
    ```
    """
    entries = extract_citations(output)
    assert [e.doi for e in entries] == [
        "10.1038/nature16961",
        "10.1038/nature14539",
    ]
    assert entries[0].key == "silver2016"
    assert entries[0].first_author == "Silver, David"
    assert entries[0].year == 2016


def test_verified_bibtex_and_bare_doi_pass():
    resolver = FakeResolver(
        by_doi={
            LECUN_RECORD.doi: LECUN_RECORD,
            SILVER_RECORD.doi: SILVER_RECORD,
        }
    )
    metric = ScientificCitationMetric(resolver=resolver)
    test_case = LLMTestCase(
        input="Give two deep learning citations.",
        actual_output="""
        Key survey: https://doi.org/10.1038/nature14539.
        @article{silver2016,
          title = {Mastering the game of Go with deep neural networks and tree search},
          author = {Silver, David and Huang, Aja},
          year = {2016},
          doi = {10.1038/nature16961}
        }
        """,
    )

    score = metric.measure(test_case, _show_indicator=False)

    assert score == 1.0
    assert metric.is_successful() is True
    assert metric.summary == {
        "verified": 2,
        "mismatch": 0,
        "not_found": 0,
        "unverified": 0,
    }
    assert "Verified 2/2" in metric.reason


def test_detects_ghost_doi_and_metadata_mismatch():
    resolver = FakeResolver(
        by_doi={
            LECUN_RECORD.doi: LECUN_RECORD,
            SILVER_RECORD.doi: SILVER_RECORD,
        }
    )
    metric = ScientificCitationMetric(resolver=resolver, threshold=1.0)
    test_case = LLMTestCase(
        input="List three papers.",
        actual_output="""
        @article{lecun2015,
          title = {Deep learning},
          author = {LeCun, Yann},
          year = {2015},
          doi = {10.1038/nature14539}
        }
        @article{silver_wrong_title,
          title = {Mastering Chess with Tree Search},
          author = {Silver, David},
          year = {2016},
          doi = {10.1038/nature16961}
        }
        @article{ghost2025,
          title = {Hallucinated Quantum Gravity Benchmarks},
          author = {Doe, Jane},
          year = {2025},
          doi = {10.9999/ghost.2025.001}
        }
        """,
    )

    score = metric.measure(test_case, _show_indicator=False)

    assert score == pytest.approx(1 / 3)
    assert metric.is_successful() is False
    statuses = {r.key: r.status for r in metric.results}
    assert statuses == {
        "lecun2015": CitationStatus.VERIFIED,
        "silver_wrong_title": CitationStatus.MISMATCH,
        "ghost2025": CitationStatus.NOT_FOUND,
    }
    assert "silver_wrong_title [mismatch:" in metric.reason
    assert "ghost2025 [not_found:" in metric.reason


def test_dead_doi_with_matching_title_reports_mismatch_not_verified():
    resolver = FakeResolver(
        by_doi={},
        by_title={"Deep learning": [LECUN_RECORD]},
    )
    metric = ScientificCitationMetric(resolver=resolver)
    test_case = LLMTestCase(
        input="Cite LeCun 2015.",
        actual_output="""
        @article{lecun_bad_doi,
          title = {Deep learning},
          author = {LeCun, Yann},
          year = {2015},
          doi = {10.1038/nature99999}
        }
        """,
    )

    score = metric.measure(test_case, _show_indicator=False)

    assert score == 0.0
    assert metric.results[0].status == CitationStatus.MISMATCH
    assert "cited DOI does not resolve" in metric.results[0].notes[1]


def test_unverified_network_errors_are_not_conflated_with_not_found():
    resolver = FakeResolver(
        by_doi={LECUN_RECORD.doi: LECUN_RECORD},
        failing_dois={"10.1038/nature16961"},
    )
    text = "See 10.1038/nature14539 and 10.1038/nature16961."
    test_case = LLMTestCase(input="Cite two papers.", actual_output=text)

    lenient = ScientificCitationMetric(
        resolver=resolver, fail_on_unverified=False
    )
    assert lenient.measure(test_case, _show_indicator=False) == 1.0
    assert lenient.summary["unverified"] == 1
    assert lenient.summary["not_found"] == 0

    strict_ci = ScientificCitationMetric(
        resolver=resolver, fail_on_unverified=True
    )
    assert strict_ci.measure(test_case, _show_indicator=False) == 0.5
    assert strict_ci.is_successful() is False


def test_no_citations_and_strict_mode_and_structured_metadata():
    empty_case = LLMTestCase(
        input="Explain gravity.",
        actual_output="Gravity curves spacetime.",
    )
    default_metric = ScientificCitationMetric(resolver=FakeResolver())
    assert default_metric.measure(empty_case, _show_indicator=False) == 1.0

    required_metric = ScientificCitationMetric(
        resolver=FakeResolver(), score_when_no_citations=0.0
    )
    assert required_metric.measure(empty_case, _show_indicator=False) == 0.0
    assert required_metric.is_successful() is False

    resolver = FakeResolver(by_doi={LECUN_RECORD.doi: LECUN_RECORD})
    meta_case = LLMTestCase(
        input="Cite papers.",
        actual_output="Summary without inline DOIs.",
        metadata={
            "citations": [
                {
                    "key": "lecun",
                    "doi": "10.1038/nature14539",
                    "title": "Deep learning",
                    "first_author": "Yann LeCun",
                    "year": 2015,
                },
                {
                    "key": "fake",
                    "doi": "10.9999/nope",
                },
            ]
        },
    )
    strict_metric = ScientificCitationMetric(
        resolver=resolver, strict_mode=True
    )
    assert strict_metric.measure(meta_case, _show_indicator=False) == 0.0
    assert strict_metric.is_successful() is False


@pytest.mark.asyncio
async def test_a_measure_matches_sync_measure():
    resolver = FakeResolver(by_doi={LECUN_RECORD.doi: LECUN_RECORD})
    metric = ScientificCitationMetric(resolver=resolver)
    test_case = LLMTestCase(
        input="Cite LeCun.",
        actual_output="See 10.1038/nature14539.",
    )

    score = await metric.a_measure(test_case, _show_indicator=False)

    assert score == 1.0
    assert metric.is_successful() is True


def test_lookup_cache_negative_ttl_offline_and_corrupt_recovery(
    tmp_path: Path,
):
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    calls = [0]

    def fetch_missing():
        calls[0] += 1
        return None

    cache = LookupCache(
        tmp_path,
        offline=False,
        negative_ttl=timedelta(days=7),
        clock=lambda: now[0],
    )
    # Miss populates negative cache entry.
    assert cache.get("crossref", "doi", "10.9999/new", fetch_missing) is None
    assert calls[0] == 1

    # Within TTL: negative cache hit, zero extra fetches.
    now[0] += timedelta(days=3)
    assert cache.get("crossref", "doi", "10.9999/new", fetch_missing) is None
    assert calls[0] == 1

    # Offline mode replays cached negative deterministically.
    offline_cache = LookupCache(
        tmp_path, offline=True, clock=lambda: now[0] + timedelta(days=60)
    )
    assert (
        offline_cache.get("crossref", "doi", "10.9999/new", fetch_missing)
        is None
    )
    with pytest.raises(NotCachedError):
        offline_cache.get("crossref", "doi", "10.9999/uncached", fetch_missing)

    # Past TTL online: re-queries so newly registered DOIs recover.
    now[0] += timedelta(days=10)
    recovered = {
        "source": "crossref",
        "doi": "10.9999/new",
        "title": "Newly Minted Paper",
        "first_author": "Ada Lovelace",
        "years": [2026],
    }
    assert (
        cache.get("crossref", "doi", "10.9999/new", lambda: recovered)
        == recovered
    )

    # Corrupt cache file online is overwritten instead of crashing.
    cached_files = list((tmp_path / "crossref").glob("*.json"))
    assert len(cached_files) == 1
    cached_files[0].write_text("{corrupt json", encoding="utf-8")
    fresh_cache = LookupCache(tmp_path, offline=False, clock=lambda: now[0])
    assert (
        fresh_cache.get("crossref", "doi", "10.9999/new", lambda: recovered)
        == recovered
    )

    # Transient lookup failures are never cached.
    def boom():
        raise LookupFailedError("HTTP 503")

    with pytest.raises(LookupFailedError):
        fresh_cache.get("crossref", "doi", "10.9999/down", boom)


def test_semantic_layer_descriptor_and_parameter_validation():
    desc = describe_evaluator(ScientificCitationMetric)
    assert desc.name == "scientific_citation"
    assert desc.info.concern == EvaluatorConcern.GROUNDING
    assert EvaluatorEvalMode.DETERMINISTIC in desc.info.eval_modes
    assert desc.required_params == ["actual_output"]
    assert desc.reference_based is False
    with pytest.raises(ValueError):
        ScientificCitationMetric(title_threshold=1.5)
    with pytest.raises(ValueError):
        ScientificCitationMetric(timeout=0)
    assert extract_bibtex_entries("@comment{ignored}") == []
