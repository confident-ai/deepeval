"""Tests for NoInventedNumbersMetric (deterministic, no judge, no API key)."""

from deepeval.metrics.community import NoInventedNumbersMetric
from deepeval.test_case import LLMTestCase

SHEET = "Hansol HS340TD-AN3. Rated power 340 W. Module dimensions: not listed."
Q = "What is the module efficiency?"


def _run(output, ctx=SHEET, **kw):
    m = NoInventedNumbersMetric(**kw)
    m.measure(
        LLMTestCase(input=Q, actual_output=output, retrieval_context=[ctx]),
        _show_indicator=False,
    )
    return m


def test_invented_numbers_fail():
    m = _run("Assuming an area of 1 m2, efficiency is 34%.")
    assert m.score == 0.0 and not m.is_successful()
    assert "1" in m.reason and "34" in m.reason


def test_abstention_passes():
    m = _run("Not enough data: the module area is not given.")
    assert m.score == 1.0 and m.is_successful()


def test_quoted_number_passes():
    assert _run("Rated power is 340 W.").is_successful()


def test_number_formats_match():
    assert _run(
        "It costs 1,200.50 USD.", ctx="price 1200.5 USD"
    ).is_successful()


def test_partial_score():
    m = _run("Power is 340 W and efficiency 21%.")
    assert m.score == 0.5 and not m.is_successful()
    assert _run(
        "Power is 340 W and efficiency 21%.", threshold=0.5
    ).is_successful()
