"""
Regression tests for `Scorer.sentence_bleu_score` on Chinese and Japanese text.

`word_tokenize` keeps a Chinese or Japanese clause, written without spaces, as one
token, so a prediction that differs from the reference in a single character
shared no unigram with it and scored 0. Offline: no model, network or API key
required.
"""

import pytest

pytest.importorskip("nltk")

import nltk

from deepeval.scorer.scorer import Scorer, _split_cjk_characters

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:  # pragma: no cover - depends on the local nltk data
    pytest.skip("nltk punkt_tab data is not installed", allow_module_level=True)


@pytest.mark.parametrize(
    "reference, prediction, expected",
    [
        # 8 of the 9 characters match.
        ("我想预订明天的航班", "我想预定明天的航班", 8 / 9),
        # 12 of the 13 characters match.
        ("明日の午後に東京へ行きます", "明日の午後に東京に行きます", 12 / 13),
    ],
)
def test_one_wrong_character_is_one_wrong_unigram(
    reference, prediction, expected
):
    assert Scorer.sentence_bleu_score(
        reference, prediction, "bleu1"
    ) == pytest.approx(expected)


def test_identical_cjk_text_scores_one():
    text = "您的账户今天将被冻结"
    for bleu_type in ["bleu1", "bleu2", "bleu3", "bleu4"]:
        assert Scorer.sentence_bleu_score(
            text, text, bleu_type
        ) == pytest.approx(1.0)


def test_only_cjk_characters_are_split():
    assert _split_cjk_characters(["I", "live", "in", "東京tower", "now"]) == [
        "I",
        "live",
        "in",
        "東",
        "京",
        "tower",
        "now",
    ]
    assert _split_cjk_characters(["서울에", "살아요"]) == ["서울에", "살아요"]


def test_english_scores_are_unchanged():
    assert Scorer.sentence_bleu_score(
        "The cat sat on the mat", "The cat sat on a mat"
    ) == pytest.approx(5 / 6)
