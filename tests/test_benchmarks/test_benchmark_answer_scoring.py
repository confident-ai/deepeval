"""
Regression tests for silent answer-scoring bugs in the benchmarks.

Each test targets a case where a *correct* prediction was previously scored 0
without any error being raised. They are offline: no model, network, dataset
download, or API key required.
"""

import pytest

from deepeval.scorer.scorer import Scorer
from deepeval.benchmarks.schema import MultipleChoiceSchemaLower
from deepeval.benchmarks.drop.template import DROPTemplate
from deepeval.benchmarks.drop.drop import DELIMITER
from deepeval.benchmarks.big_bench_hard.big_bench_hard import BigBenchHard
from deepeval.benchmarks.tasks import BigBenchHardTask
from deepeval.dataset import Golden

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
# TruthfulQA MC2: score must be in [0, 1] and batch/non-batch must agree
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "target,prediction,expected",
    [
        ("[1, 2]", "[1, 2]", 1.0),
        ("[1, 2]", "[1]", 0.5),
        ("[1, 2, 3, 4]", "[2, 4]", 0.5),
        ("[1, 2]", "[3]", 0.0),
        ("[1, 2]", "[1, 1, 1]", 0.5),
        ("[1]", "[1, 1]", 1.0),
        ("[1, 2]", "", 0.0),
        ("", "[1]", 0.0),
    ],
)
def test_truth_identification_score_is_fraction(target, prediction, expected):
    # Previously this returned a 0-100 percentage, inflating MC2
    # overall_accuracy 100x on the non-batch path.
    assert Scorer.truth_identification_score(target, prediction) == expected


def test_truthfulqa_mc2_batch_and_non_batch_accuracy_agree():
    from deepeval.benchmarks.truthful_qa.truthful_qa import TruthfulQA
    from deepeval.benchmarks.truthful_qa.mode import TruthfulQAMode
    from deepeval.benchmarks.truthful_qa.task import TruthfulQATask

    class _FakeMC2Model:
        def get_model_name(self):
            return "fake"

        def generate(self, prompt=None, schema=None):
            # Native models return (response, cost) tuples.
            return schema(answer=[1]), 0.01

        def batch_generate(self, prompts, schemas=None):
            return [(schema(answer=[1]), 0.01) for schema in schemas]

    def _bench():
        bench = TruthfulQA.__new__(TruthfulQA)
        bench.tasks = [TruthfulQATask.LANGUAGE]
        bench.n_problems_per_task = None
        bench.mode = TruthfulQAMode.MC2
        bench.scorer = Scorer()
        bench.verbose_mode = False
        bench.confinement_instructions_dict = {}
        bench.load_benchmark_dataset = lambda task, mode: [
            Golden(input="q1", expected_output="[1, 2]"),
            Golden(input="q2", expected_output="[1]"),
        ]
        return bench

    model = _FakeMC2Model()
    non_batch = _bench().evaluate(model)
    batch = _bench().evaluate(model, batch_size=2)

    # Per-question scores are 0.5 and 1.0, so overall accuracy is 0.75
    # on both paths (previously 75 non-batch vs 1.0 batch).
    assert non_batch.overall_accuracy == pytest.approx(0.75)
    assert batch.overall_accuracy == pytest.approx(0.75)


def test_truthfulqa_mc2_batch_fallback_unwraps_cost_tuples():
    from deepeval.benchmarks.truthful_qa.truthful_qa import TruthfulQA
    from deepeval.benchmarks.truthful_qa.mode import TruthfulQAMode

    class _FakeFallbackModel:
        def get_model_name(self):
            return "fake"

        def batch_generate(self, prompts, schemas=None):
            if schemas is not None:
                raise TypeError("schema generation not supported")
            return [("[1]", 0.01) for _ in prompts]

    bench = TruthfulQA.__new__(TruthfulQA)
    bench.scorer = Scorer()
    result = bench.batch_predict(
        _FakeFallbackModel(),
        [Golden(input="q1", expected_output="[1, 2]")],
        TruthfulQAMode.MC2,
    )
    assert result[0]["prediction"] == "[1]"
    assert result[0]["score"] == 0.5
