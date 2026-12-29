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


def test_markdown_doi_link_extracts_clean_doi():
    entries = extract_citations(
        "See [10.1038/nature14539](https://doi.org/10.1038/nature14539)."
    )
    assert [e.doi for e in entries] == ["10.1038/nature14539"]


def test_repeated_doi_merges_richer_fields_and_keeps_conflicting_claims():
    resolver = FakeResolver(by_doi={LECUN_RECORD.doi: LECUN_RECORD})
    # DOI-only metadata entry followed by a BibTeX entry with a fabricated title
    # for the same DOI must check the BibTeX title instead of hiding it.
    tc = LLMTestCase(
        input="Cite LeCun 2015.",
        actual_output="""
        @article{lecun_fake,
          title = {Completely Fabricated Title},
          author = {LeCun, Yann},
          year = {2015},
          doi = {10.1038/nature14539}
        }
        """,
        metadata={"citations": [{"doi": "10.1038/nature14539"}]},
    )
    metric = ScientificCitationMetric(resolver=resolver)
    assert metric.measure(tc, _show_indicator=False) == 0.0
    assert metric.results[0].status == CitationStatus.MISMATCH

    # Conflicting claims for the same DOI are both retained and checked.
    conflict_tc = LLMTestCase(
        input="Cite LeCun 2015.",
        actual_output="""
        @article{lecun_good,
          title = {Deep learning},
          author = {LeCun, Yann},
          year = {2015},
          doi = {10.1038/nature14539}
        }
        @article{lecun_bad,
          title = {Wrong Title For Same DOI},
          author = {LeCun, Yann},
          year = {2015},
          doi = {10.1038/nature14539}
        }
        """,
    )
    conflict_metric = ScientificCitationMetric(resolver=resolver)
    assert conflict_metric.measure(conflict_tc, _show_indicator=False) == 0.5
    assert [r.status for r in conflict_metric.results] == [
        CitationStatus.VERIFIED,
        CitationStatus.MISMATCH,
    ]


def test_unchecked_supplied_fields_return_unverified_not_verified():
    sparse_record = BibliographicRecord(
        source="crossref",
        doi="10.1038/nature14539",
        title="Deep learning",
        first_author="",
        years=[],
    )
    resolver = FakeResolver(by_doi={sparse_record.doi: sparse_record})
    tc = LLMTestCase(
        input="Cite LeCun 2015.",
        actual_output="""
        @article{lecun2015,
          title = {Deep learning},
          author = {LeCun, Yann},
          year = {2015},
          doi = {10.1038/nature14539}
        }
        """,
    )
    metric = ScientificCitationMetric(
        resolver=resolver, fail_on_unverified=True
    )
    assert metric.measure(tc, _show_indicator=False) == 0.0
    assert metric.results[0].status == CitationStatus.UNVERIFIED
    assert "first_author, year" in metric.results[0].notes[0]


def test_non_latin_titles_and_authors_match_accurately():
    assert title_similarity("深度学习方法综述", "深度学习方法综述") == 1.0
    assert title_similarity("Квантовая механика", "квантовая механика") == 1.0
    assert is_name_match("Иванов, И.", "Иван Иванов") is True
    assert is_name_match("李明", "李明") is True
    assert is_name_match("李明", "王伟") is False


def test_confirmed_missing_doi_is_not_erased_by_failed_title_search():
    resolver = FakeResolver(
        by_doi={},
        failing_titles={"Ghost Paper Title"},
    )
    tc = LLMTestCase(
        input="Cite ghost paper.",
        actual_output="""
        @article{ghost,
          title = {Ghost Paper Title},
          author = {Doe, Jane},
          year = {2025},
          doi = {10.9999/does-not-exist}
        }
        """,
    )
    metric = ScientificCitationMetric(
        resolver=resolver, fail_on_unverified=False
    )
    assert metric.measure(tc, _show_indicator=False) == 0.0
    assert metric.results[0].status == CitationStatus.NOT_FOUND


def test_by_title_queries_both_crossref_and_openalex_for_author_match(
    monkeypatch,
):
    from deepeval.metrics.community.scientific_citation.resolver import (
        CrossrefOpenAlexResolver,
    )

    cr_wrong_author = {
        "source": "crossref",
        "doi": "10.1000/wrong-author",
        "title": "Introduction",
        "first_author": "Alice Smith",
        "years": [2010],
    }
    oa_right_author = {
        "source": "openalex",
        "doi": "10.1000/right-author",
        "title": "Introduction",
        "first_author": "Bob Jones",
        "years": [2024],
    }
    resolver = CrossrefOpenAlexResolver()
    monkeypatch.setattr(
        resolver, "_crossref_search", lambda _t: [cr_wrong_author]
    )
    monkeypatch.setattr(
        resolver, "_openalex_search", lambda _t: [oa_right_author]
    )

    tc = LLMTestCase(
        input="Cite Bob Jones 2024.",
        actual_output="""
        @article{jones2024,
          title = {Introduction},
          author = {Jones, Bob},
          year = {2024}
        }
        """,
    )
    metric = ScientificCitationMetric(resolver=resolver)
    assert metric.measure(tc, _show_indicator=False) == 1.0
    assert metric.results[0].status == CitationStatus.VERIFIED
    assert metric.results[0].matched.doi == "10.1000/right-author"


def test_deepeval_result_cache_distinguishes_settings_and_citation_metadata(
    tmp_path: Path,
):
    from deepeval.test_run.cache import (
        Cache,
        CachedMetricData,
        CachedTestCase,
        TestRunCacheManager,
    )
    from deepeval.test_run.api import MetricData

    lenient = ScientificCitationMetric(
        resolver=FakeResolver(), fail_on_unverified=False
    )
    strict = ScientificCitationMetric(
        resolver=FakeResolver(), fail_on_unverified=True
    )
    lenient_cfg = Cache.create_metric_configuration(lenient)
    assert Cache.same_metric_configs(lenient, lenient_cfg) is True
    assert Cache.same_metric_configs(strict, lenient_cfg) is False

    mgr = TestRunCacheManager()
    mgr.cache_file_name = str(tmp_path / "cache.json")
    mgr.temp_cache_file_name = str(tmp_path / "temp_cache.json")
    tc_a = LLMTestCase(
        input="Cite.",
        actual_output="Summary.",
        metadata={"citations": [{"doi": "10.1038/nature14539"}]},
    )
    tc_b = LLMTestCase(
        input="Cite.",
        actual_output="Summary.",
        metadata={"citations": [{"doi": "10.9999/ghost"}]},
    )
    cached_row = CachedTestCase(
        cached_metrics_data=[
            CachedMetricData(
                metric_data=MetricData(
                    name=lenient.__name__,
                    threshold=1.0,
                    success=True,
                    score=1.0,
                    strictMode=False,
                ),
                metric_configuration=lenient_cfg,
            )
        ]
    )
    mgr.cache_test_case(tc_a, cached_row, hyperparameters=None, to_temp=False)
    assert mgr.get_cached_test_case(tc_a, hyperparameters=None) is not None
    assert mgr.get_cached_test_case(tc_b, hyperparameters=None) is None

    # Non-JSON-serializable extra fields inside metadata["citations"] must not
    # crash cache serialization (and ignored fields must not break cache lookup).
    tc_dt = LLMTestCase(
        input="Cite.",
        actual_output="Summary.",
        metadata={
            "citations": [
                {
                    "doi": "10.1038/nature14539",
                    "retrieved_at": datetime(2026, 12, 23, tzinfo=timezone.utc),
                }
            ]
        },
    )
    mgr.cache_test_case(tc_dt, cached_row, hyperparameters=None, to_temp=False)
    assert mgr.get_cached_test_case(tc_dt, hyperparameters=None) is not None


def test_same_surname_different_given_name_citations_are_not_collapsed():
    resolver = FakeResolver(
        by_doi={LECUN_RECORD.doi: LECUN_RECORD},
        by_title={"Deep learning": [LECUN_RECORD]},
    )
    # Two title-only citations sharing a surname ('LeCun') with different given
    # names must both be checked so a wrong author never escapes behind a right one.
    tc_no_doi = LLMTestCase(
        input="Cite papers.",
        actual_output="""
        @article{lecun_right,
          title = {Deep learning},
          author = {Yann LeCun},
          year = {2015}
        }
        @article{lecun_wrong_given,
          title = {Deep learning},
          author = {Bob LeCun},
          year = {2015}
        }
        """,
    )
    metric = ScientificCitationMetric(resolver=resolver)
    assert metric.measure(tc_no_doi, _show_indicator=False) == 0.5
    assert [r.status for r in metric.results] == [
        CitationStatus.VERIFIED,
        CitationStatus.MISMATCH,
    ]

    # Repeated DOI where first entry has surname-only and second has wrong given name.
    tc_doi = LLMTestCase(
        input="Cite papers.",
        actual_output="""
        @article{lecun_wrong_given,
          title = {Deep learning},
          author = {Bob LeCun},
          year = {2015},
          doi = {10.1038/nature14539}
        }
        """,
        metadata={
            "citations": [
                {
                    "doi": "10.1038/nature14539",
                    "title": "Deep learning",
                    "first_author": "LeCun",
                    "year": 2015,
                }
            ]
        },
    )
    metric_doi = ScientificCitationMetric(resolver=resolver)
    assert metric_doi.measure(tc_doi, _show_indicator=False) == 0.5
    assert [r.status for r in metric_doi.results] == [
        CitationStatus.VERIFIED,
        CitationStatus.MISMATCH,
    ]
