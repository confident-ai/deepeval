"""
Regression tests for `Scorer.rouge_score` on non-Latin text.

`rouge_score`'s default tokenizer keeps only `[a-z0-9]`, so text in other scripts produced no tokens:
identical Hindi/Malayalam/Chinese texts scored 0, and two different texts that shared only an embedded
English word scored 1. Offline: no model, network or API key required.
"""

import pytest

pytest.importorskip("rouge_score")

from rouge_score import rouge_scorer

from deepeval.scorer.scorer import Scorer, _UnicodeRougeTokenizer

SCORE_TYPES = ["rouge1", "rouge2", "rougeL"]

NON_LATIN = [
    "आपका खाता आज बंद हो जाएगा",  # Hindi
    "നിങ്ങളുടെ അക്കൗണ്ട് ഇന്ന് ബ്ലോക്ക് ആകും",  # Malayalam
    "Ваш аккаунт будет заблокирован сегодня",  # Russian
    "سيتم حظر حسابك اليوم",  # Arabic
    "您的账户今天将被冻结",  # Chinese
    "アカウントは今日ロックされます",  # Japanese
]


@pytest.mark.parametrize("score_type", SCORE_TYPES)
@pytest.mark.parametrize("text", NON_LATIN)
def test_identical_non_latin_text_scores_one(text, score_type):
    assert Scorer.rouge_score(text, text, score_type) == pytest.approx(1.0)


@pytest.mark.parametrize("score_type", SCORE_TYPES)
def test_shared_english_word_does_not_make_different_texts_match(score_type):
    # Previously only "kyc" survived tokenization on both sides, so this scored 1.0.
    target = "आपका KYC आज बंद"
    prediction = "मौसम KYC अच्छा रहेगा"
    assert Scorer.rouge_score(target, prediction, score_type) < 0.5


def test_partial_overlap_in_devanagari_is_scored():
    target = "आपका खाता आज बंद हो जाएगा"
    prediction = "आपका खाता कल बंद होगा"
    score = Scorer.rouge_score(target, prediction, "rouge1")
    assert 0.0 < score < 1.0


@pytest.mark.parametrize(
    "text",
    [
        "The company was founded in 2016.",
        "Running runners ran; it's a well-known fact (see e.g. RFC-2119)!",
        "  mixed CASE, punctuation... and_underscores 123abc  ",
    ],
)
def test_ascii_tokens_match_rouge_score_default_tokenizer(text):
    default = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)._tokenizer
    assert _UnicodeRougeTokenizer(use_stemmer=True).tokenize(
        text
    ) == default.tokenize(text)


def test_cjk_is_split_into_characters():
    assert _UnicodeRougeTokenizer().tokenize("您的账户") == [
        "您",
        "的",
        "账",
        "户",
    ]


def test_combining_marks_stay_inside_words():
    # Devanagari vowel signs and virama are combining marks; they must not split words.
    assert _UnicodeRougeTokenizer().tokenize("मुझे क्या") == ["मुझे", "क्या"]


@pytest.mark.parametrize("score_type", SCORE_TYPES)
@pytest.mark.parametrize(
    "composed, decomposed",
    [
        ("café au lait", "cafe\u0301 au lait"),
        ("ഒരു കൊല്ലം", "ഒരു \u0d15\u0d46\u0d3e\u0d32\u0d4d\u0d32\u0d02"),
        ("কোন দিন", "\u0995\u09c7\u09be\u09a8 দিন"),
    ],
)
def test_composed_and_decomposed_text_match(composed, decomposed, score_type):
    assert Scorer.rouge_score(composed, decomposed, score_type) == 1.0


def test_zero_width_joiners_stay_inside_words():
    tokenizer = _UnicodeRougeTokenizer()
    # Persian uses ZWNJ inside words; older Malayalam text writes chillu letters with ZWJ.
    assert tokenizer.tokenize("می\u200cخواهم بروم") == ["می\u200cخواهم", "بروم"]
    assert tokenizer.tokenize("അവന്\u200d വന്നു") == [
        "അവന്\u200d",
        "വന്നു",
    ]
    # A joiner outside a word is not a token.
    assert tokenizer.tokenize("\u200c a") == ["a"]


@pytest.mark.parametrize("score_type", SCORE_TYPES)
def test_different_emoji_do_not_match(score_type):
    # The invisible variation selector after each emoji used to be kept as a word.
    text, other = "\u2600\ufe0f", "\u2708\ufe0f"
    assert Scorer.rouge_score(text, other, score_type) == 0.0


@pytest.mark.parametrize(
    "text, expected",
    [
        ("\u2600\ufe0fhello\u2600\ufe0f", ["hello"]),
        ("press 1\ufe0f\u20e3 now", ["press", "1", "now"]),  # keycap digit
        (
            "\u2764\ufe0f\u200d\U0001f525 hot",
            ["hot"],
        ),  # emoji joined with a ZWJ
        ("a \u25cc\u0301 b", ["a", "b"]),  # accent on a symbol
        (
            "\u845b\U000e0100\u57ce",
            ["\u845b", "\u57ce"],
        ),  # Han + variation selector
        ("\u30c8\u309a\u30c8a", ["\u30c8\u309a", "\u30c8", "a"]),  # Ainu kana
    ],
)
def test_marks_without_a_letter_are_not_words(text, expected):
    assert _UnicodeRougeTokenizer().tokenize(text) == expected
