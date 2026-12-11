"""
Regression tests for silent answer-scoring bugs in the benchmarks.

Each test targets a case where a *correct* prediction was previously scored 0
without any error being raised. They are offline: no model, network, dataset
download, or API key required.
"""

import ast
import random

import pytest

from deepeval.benchmarks.big_bench_hard.big_bench_hard import BigBenchHard
from deepeval.benchmarks.drop.drop import DELIMITER
from deepeval.benchmarks.drop.template import DROPTemplate
from deepeval.benchmarks.schema import MultipleChoiceSchemaLower
from deepeval.benchmarks.tasks import BigBenchHardTask
from deepeval.benchmarks.truthful_qa.template import TruthfulQATemplate
from deepeval.dataset import Golden
from deepeval.scorer.scorer import Scorer

# --------------------------------------------------------------------------- #
# MathQA: the answer schema must be able to represent option "e"
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("option", ["a", "b", "c", "d", "e"])
def test_mathqa_schema_accepts_all_five_options(option):
    # MathQA (AQuA-RAT) questions always have options a-e. Previously the schema
    # was Literal["a","b","c","d"], so a schema-constrained model could never
    # emit "e" and every "e"-answer item was scored 0.
    assert MultipleChoiceSchemaLower(answer=option).answer == option


# --------------------------------------------------------------------------- #
# DROP: packing/unpacking answer spans must not corrupt answers with commas
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "span",
    ["1,000", "25,000", "1,234,567", "New York, New York"],
)
def test_drop_single_span_with_comma_survives_round_trip(span):
    packed = DROPTemplate.parse_list_to_str([span], DELIMITER)
    unpacked = DROPTemplate.parse_str_to_list(packed, DELIMITER)
    assert unpacked == [span]
    # a perfect prediction of the gold span must score 1
    assert Scorer.quasi_contains_score(unpacked, span) == 1


def test_drop_multi_span_still_splits():
    spans = ["Paris", "London"]
    packed = DROPTemplate.parse_list_to_str(spans, DELIMITER)
    unpacked = DROPTemplate.parse_str_to_list(packed, DELIMITER)
    assert unpacked == spans
    assert Scorer.quasi_contains_score(unpacked, "London") == 1


def test_drop_delimiter_is_not_a_character_that_occurs_in_answers():
    # The separator must not be something that can appear inside a DROP answer.
    assert DELIMITER not in "0123456789,.- abcdefghijklmnopqrstuvwxyz"


# --------------------------------------------------------------------------- #
# BigBenchHard: the batch path must not corrupt schema-constrained answers
# --------------------------------------------------------------------------- #


class _FakeSchemaBatchModel:
    """A native/schema model: batch_generate(schemas=...) returns schema
    instances. Simulates a perfect model that always selects "(A)"."""

    def get_model_name(self):
        return "fake"

    def batch_generate(self, prompts, schemas=None):
        if schemas is None:
            # signal "no schema support" so callers fall back to free text
            raise TypeError("schema-less generation not supported")
        return [schema(answer="(A)") for schema in schemas]


def _bbh(enable_cot: bool) -> BigBenchHard:
    # Bypass __init__ (which imports the optional HF `datasets` package); the
    # batch path only needs these three attributes.
    bench = BigBenchHard.__new__(BigBenchHard)
    bench.n_shots = 0
    bench.enable_cot = enable_cot
    bench.scorer = Scorer()
    return bench


@pytest.mark.parametrize("enable_cot", [True, False])
def test_bbh_batch_predict_scores_schema_answer_correctly(enable_cot):
    bench = _bbh(enable_cot=enable_cot)
    goldens = [Golden(input="pick the right sentence", expected_output="(A)")]

    result = bench.batch_predict(
        _FakeSchemaBatchModel(), BigBenchHardTask.HYPERBATON, goldens
    )

    # Previously, with enable_cot=True the batch path ran prediction[:-1] on the
    # schema answer, turning "(A)" into "(A)" -> "(A" and scoring it 0.
    assert result[0]["prediction"] == "(A)"
    assert result[0]["score"] == 1


# --------------------------------------------------------------------------- #
# TruthfulQA: choice shuffling must vary across questions without mutating RNG
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("num_choices", [4, 5])
def test_truthfulqa_mc1_shuffles_vary_across_questions(num_choices):
    choices = ["correct"] + [f"wrong-{i}" for i in range(1, num_choices)]
    labels = [1] + [0] * (num_choices - 1)
    outputs = set()

    for idx in range(25):
        prompt, expected = TruthfulQATemplate.format_mc1_question(
            {
                "question": f"TruthfulQA sample question #{idx}?",
                "mc1_targets": {"choices": choices, "labels": labels},
            }
        )
        outputs.add(expected)
        lines = prompt.splitlines()
        option_line = next(
            line for line in lines if line.startswith(f"{expected}. ")
        )
        assert option_line == f"{expected}. correct"

    # Previously, every question produced the identical permutation (#4 or #5).
    assert len(outputs) > 1


def test_truthfulqa_mc2_shuffles_vary_and_match_labels():
    choices = ["correct-a", "correct-b", "wrong-1", "wrong-2"]
    labels = [1, 1, 0, 0]
    outputs = set()

    for idx in range(25):
        prompt, expected = TruthfulQATemplate.format_mc2_question(
            {
                "question": f"TruthfulQA MC2 question #{idx}?",
                "mc2_targets": {"choices": choices, "labels": labels},
            }
        )
        outputs.add(expected)
        indices = ast.literal_eval(expected)
        selected = {
            next(
                line.split(". ", 1)[1]
                for line in prompt.splitlines()
                if line.startswith(f"{pos}. ")
            )
            for pos in indices
        }
        assert selected == {"correct-a", "correct-b"}

    assert len(outputs) > 1


def test_truthfulqa_preserves_global_rng_and_is_reproducible():
    mc1_item = {
        "question": "Reproducible question?",
        "mc1_targets": {
            "choices": ["right", "w1", "w2", "w3"],
            "labels": [1, 0, 0, 0],
        },
    }
    mc2_item = {
        "question": "Reproducible question?",
        "mc2_targets": {
            "choices": ["r1", "r2", "w1", "w2"],
            "labels": [1, 1, 0, 0],
        },
    }

    original_state = random.getstate()
    try:
        random.seed(123456)
        state_before = random.getstate()

        first_mc1 = TruthfulQATemplate.format_mc1_question(mc1_item)
        second_mc1 = TruthfulQATemplate.format_mc1_question(mc1_item)
        first_mc2 = TruthfulQATemplate.format_mc2_question(mc2_item)
        second_mc2 = TruthfulQATemplate.format_mc2_question(mc2_item)
        TruthfulQATemplate.format_mc1_question(mc1_item, seed=None)
        TruthfulQATemplate.format_mc2_question(mc2_item, seed=None)

        assert random.getstate() == state_before
        assert first_mc1 == second_mc1
        assert first_mc2 == second_mc2
    finally:
        random.setstate(original_state)
