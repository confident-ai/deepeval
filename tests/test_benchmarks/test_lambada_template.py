import pytest

from deepeval.benchmarks.lambada.template import LAMBADATemplate


@pytest.mark.parametrize(
    "text, context, target, answer",
    [
        ("One more word", "", "One more", "word"),
        ("It was late. She went home.", "It was late.", "She went", "home"),
        ('"Ready?"\nHe said "yes!"', '"Ready?"', 'He said "', "yes"),
        ("He nodded. Finally", "He nodded.", "", "Finally"),
    ],
)
def test_lambada_masks_the_same_word_it_scores(text, context, target, answer):
    data = {"text": text}
    prompt = (
        f"Context: {context}\nTarget Sentence: {target} ____ \nTarget Word:"
    )

    assert LAMBADATemplate.format_question(data, include_answer=False) == prompt
    assert LAMBADATemplate.format_answer(data) == answer
    assert LAMBADATemplate.format_question(data) == f"{prompt} {answer}\n\n"


@pytest.mark.parametrize("text", ["", "  ...?!  "])
def test_lambada_rejects_passages_without_a_target_word(text):
    with pytest.raises(ValueError, match="target word"):
        LAMBADATemplate.format_question({"text": text})
    with pytest.raises(ValueError, match="target word"):
        LAMBADATemplate.format_answer({"text": text})
