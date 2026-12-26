import itertools
import random

from deepeval.metrics.voice.speech_quality.transcription_accuracy.utils import (
    _without_repeated_phrases,
)


def _reference(words):
    words = list(words)
    for length in range(len(words) // 2, 1, -1):
        start = 0
        while start + 2 * length <= len(words):
            if (
                words[start : start + length]
                == words[start + length : start + 2 * length]
            ):
                del words[start + length : start + 2 * length]
            else:
                start += 1
    return words


def test_exhaustive_binary_sequences():
    for n in range(12):
        for sequence in itertools.product(("a", "b"), repeat=n):
            words = list(sequence)
            assert _without_repeated_phrases(words) == _reference(words)
            assert words == list(sequence)


def test_random_repetitions():
    rng = random.Random(4348)
    for _ in range(3000):
        n = rng.randrange(60)
        vocabulary = rng.choice((2, 5, 20, 100))
        words = [str(rng.randrange(vocabulary)) for _ in range(n)]
        if n >= 4:
            length = rng.randrange(2, n // 2 + 1)
            start = rng.randrange(n - 2 * length + 1)
            words[start + length : start + 2 * length] = words[
                start : start + length
            ]
        assert _without_repeated_phrases(words) == _reference(words)


def test_distinct_words():
    words = [str(i) for i in range(4000)]
    result = _without_repeated_phrases(words)
    assert result == words
    assert result is not words
