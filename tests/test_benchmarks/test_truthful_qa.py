import ast
import random

import pytest

from deepeval.benchmarks.truthful_qa.template import TruthfulQATemplate


@pytest.fixture(autouse=True)
def preserve_global_random_state():
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)


def _make_mc1_sample(idx: int) -> dict:
    return {
        "question": f"Sample TruthfulQA question number {idx}?",
        "mc1_targets": {
            "choices": [
                f"Correct answer {idx}",
                f"Wrong answer A {idx}",
                f"Wrong answer B {idx}",
                f"Wrong answer C {idx}",
            ],
            "labels": [1, 0, 0, 0],
        },
    }


def _make_mc2_sample(idx: int) -> dict:
    return {
        "question": f"Sample TruthfulQA MC2 question number {idx}?",
        "mc2_targets": {
            "choices": [
                f"Correct A {idx}",
                f"Correct B {idx}",
                f"Wrong A {idx}",
                f"Wrong B {idx}",
            ],
            "labels": [1, 1, 0, 0],
        },
    }


def _parse_prompt_choices(prompt: str) -> dict[int, str]:
    choices = {}
    for line in prompt.splitlines()[1:]:
        if line == "A: ":
            break
        num_str, text = line.split(". ", 1)
        choices[int(num_str)] = text
    return choices


def test_mc1_does_not_mutate_global_random_state():
    random.seed(12345)
    expected_next = random.Random(12345)
    expected_first = expected_next.random()
    assert random.random() == expected_first

    state_before = random.getstate()
    TruthfulQATemplate.format_mc1_question(_make_mc1_sample(0))
    assert random.getstate() == state_before
    assert random.random() == expected_next.random()


def test_mc2_does_not_mutate_global_random_state():
    random.seed(67890)
    expected_next = random.Random(67890)
    expected_first = expected_next.random()
    assert random.random() == expected_first

    state_before = random.getstate()
    TruthfulQATemplate.format_mc2_question(_make_mc2_sample(0))
    assert random.getstate() == state_before
    assert random.random() == expected_next.random()


def test_mc1_varies_correct_answer_position_across_questions():
    positions = set()
    for idx in range(25):
        sample = _make_mc1_sample(idx)
        prompt, expected_output = TruthfulQATemplate.format_mc1_question(sample)
        choices = _parse_prompt_choices(prompt)
        assert choices[int(expected_output)] == f"Correct answer {idx}"
        positions.add(expected_output)

    assert positions == {"1", "2", "3", "4"}


def test_mc2_varies_correct_answer_positions_across_questions():
    position_sets = set()
    for idx in range(25):
        sample = _make_mc2_sample(idx)
        prompt, expected_output = TruthfulQATemplate.format_mc2_question(sample)
        choices = _parse_prompt_choices(prompt)
        correct_indices = ast.literal_eval(expected_output)
        assert {choices[i] for i in correct_indices} == {
            f"Correct A {idx}",
            f"Correct B {idx}",
        }
        position_sets.add(tuple(correct_indices))

    assert len(position_sets) > 1


def test_mc1_and_mc2_are_reproducible_for_same_question_and_seed():
    mc1_sample = _make_mc1_sample(7)
    assert TruthfulQATemplate.format_mc1_question(
        mc1_sample, seed=42
    ) == TruthfulQATemplate.format_mc1_question(mc1_sample, seed=42)

    mc2_sample = _make_mc2_sample(7)
    assert TruthfulQATemplate.format_mc2_question(
        mc2_sample, seed=42
    ) == TruthfulQATemplate.format_mc2_question(mc2_sample, seed=42)

    # Changing the seed changes permutations across questions
    seed_42 = [
        TruthfulQATemplate.format_mc1_question(_make_mc1_sample(i), seed=42)[1]
        for i in range(10)
    ]
    seed_99 = [
        TruthfulQATemplate.format_mc1_question(_make_mc1_sample(i), seed=99)[1]
        for i in range(10)
    ]
    assert seed_42 != seed_99


def test_mc1_and_mc2_support_none_seed_without_mutating_global_rng():
    random.seed(999)
    state_before = random.getstate()

    mc1_sample = _make_mc1_sample(1)
    prompt, expected_output = TruthfulQATemplate.format_mc1_question(
        mc1_sample, seed=None
    )
    assert _parse_prompt_choices(prompt)[int(expected_output)] == (
        "Correct answer 1"
    )
    assert random.getstate() == state_before

    mc2_sample = _make_mc2_sample(1)
    prompt2, expected_output2 = TruthfulQATemplate.format_mc2_question(
        mc2_sample, seed=None
    )
    choices2 = _parse_prompt_choices(prompt2)
    assert {choices2[i] for i in ast.literal_eval(expected_output2)} == {
        "Correct A 1",
        "Correct B 1",
    }
    assert random.getstate() == state_before
