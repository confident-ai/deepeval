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
from deepeval.benchmarks.drop.drop import ANSWER_DELIMITER, DELIMITER, DROP
from deepeval.benchmarks.big_bench_hard.big_bench_hard import BigBenchHard
from deepeval.benchmarks.tasks import BigBenchHardTask, DROPTask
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


@pytest.mark.parametrize("delimiter", [DELIMITER, ANSWER_DELIMITER])
def test_drop_delimiter_is_not_a_character_that_occurs_in_answers(delimiter):
    # The separator must not be something that can appear inside a DROP answer.
    assert delimiter not in "0123456789,.- abcdefghijklmnopqrstuvwxyz"


# --------------------------------------------------------------------------- #
# DROP: a multi-part answer needs all of its parts, alternatives only need one
# --------------------------------------------------------------------------- #

_NO_DATE = {"day": "", "month": "", "year": ""}


def _drop_row(*answers, question="Which players scored?", validated=True):
    """A dataset row. Each answer is a number, a date or a list of spans."""
    rows = [
        {
            "number": answer if isinstance(answer, str) else "",
            "date": answer if isinstance(answer, dict) else _NO_DATE,
            "spans": answer if isinstance(answer, list) else [],
        }
        for answer in answers
    ]
    validated_rows = rows if validated else []
    return {
        "section_id": DROPTask.NFL_3285.value,
        "passage": "A passage.",
        "question": question,
        "answer": rows[0],
        "validated_answers": {
            key: [row[key] for row in validated_rows]
            for key in ("number", "date", "spans")
        },
    }


class _Rows(list):
    def filter(self, function):
        return _Rows(row for row in self if function(row))


class _FakeDROPModel:
    """Gives the same answer to every question, one by one or in a batch."""

    def __init__(self, answer):
        self.answer = answer

    def generate(self, prompt, schema):
        return schema.model_construct(answer=self.answer)

    def batch_generate(self, prompts, schemas):
        return [self.generate(p, s) for p, s in zip(prompts, schemas)]


def _score_drop(row, answer):
    benchmark = DROP(tasks=[DROPTask.NFL_3285], n_shots=1)
    benchmark.dataset = {
        "train": [_drop_row("3", validated=False)],
        "validation": _Rows([row]),
    }
    goldens = benchmark.load_benchmark_dataset(DROPTask.NFL_3285)
    model = _FakeDROPModel(answer)
    single = benchmark.predict(model, goldens[0])["score"]
    [batched] = benchmark.batch_predict(model, goldens)
    assert single == batched["score"]
    return single


@pytest.mark.parametrize(
    "prediction, score",
    [
        ("Blake Bortles, Marqise Lee", 1),
        ("Blake Bortles and Marqise Lee", 1),
        ("Marqise Lee, Blake Bortles", 1),
        ("Blake Bortles", 0),
        ("Marqise Lee", 0),
        ("Blake Bortles, Blake Bortles", 0),
        ("Blake Bortles, Marqise Lee, Chad Henne", 0),
        ("", 0),
    ],
)
def test_drop_multi_part_answer_needs_every_part(prediction, score):
    # Previously one part scored 1 and the full answer scored 0.
    row = _drop_row(["Blake Bortles", "Marqise Lee"])
    assert _score_drop(row, prediction) == score


@pytest.mark.parametrize(
    "prediction, score",
    [
        ("Chaz Schilens", 1),
        ("JaMarcus Russell", 1),
        ("Chaz Schilens, JaMarcus Russell", 0),
    ],
)
def test_drop_alternative_answers_need_only_one(prediction, score):
    row = _drop_row(["Chaz Schilens"], ["JaMarcus Russell"])
    assert _score_drop(row, prediction) == score


@pytest.mark.parametrize(
    "prediction, score",
    [("Lee", 1), ("Bortles, Lee", 1), ("Bortles", 0), ("Lee, Henne", 0)],
)
def test_drop_annotators_can_disagree_on_the_number_of_parts(prediction, score):
    row = _drop_row(["Bortles", "Lee"], ["Lee"], ["Bortles", "Henne"])
    assert _score_drop(row, prediction) == score


@pytest.mark.parametrize(
    "parts, prediction, score",
    [
        (["York", "New York"], "York and New York", 1),
        (["York", "New York"], "New York", 0),
        (["Romeo and Juliet", "Hamlet"], "Hamlet and Romeo and Juliet", 1),
        (["New York, New York", "Boston"], "Boston, New York, New York", 1),
        (["3", "3"], "3, 3", 1),
        (["3", "3"], "3", 0),
        (["Lee"], "Lee and", 0),
        (["the", "Broncos"], "the, Broncos", 1),
        (["the", "Broncos"], "the", 0),
        (
            ["New York", "City Hall", "New York City"],
            "New York, City Hall, New York City",
            1,
        ),
        (["Jews", "and the workers"], "Jews, and the workers", 1),
        (["Jews", "and the workers"], "the workers and Jews", 1),
        (["Jews", "and the workers"], "and the workers", 0),
        (["Andes", "Grand"], "Grand, Andes", 1),
        (["1,000", "5,000"], "1,000,5,000", 1),
        (["1,000", "5,000"], "1000 and 5000", 1),
    ],
)
def test_drop_parts_that_overlap(parts, prediction, score):
    assert Scorer.quasi_contains_all_parts_score([parts], prediction) == score


@pytest.mark.parametrize(
    "separator",
    [",", ", ", ";", "/", "\n", " & ", " and ", " AND ", ", and "],
)
def test_drop_parts_can_be_separated_in_different_ways(separator):
    parts = ["Paris", "New York"]
    for prediction in (separator.join(parts), separator.join(parts[::-1])):
        assert Scorer.quasi_contains_all_parts_score([parts], prediction) == 1
    assert (
        Scorer.quasi_contains_all_parts_score([parts], f"Paris{separator}") == 0
    )


def test_drop_long_runaway_prediction_is_rejected():
    parts = ["Paris", "New York"]
    for prediction in ("Paris, " * 5000, "," * 5000):
        assert Scorer.quasi_contains_all_parts_score([parts], prediction) == 0


@pytest.mark.parametrize(
    "prediction, score",
    [
        ("Matthew Stafford", 1),
        ("Matthew Stafford, Brett Favre", 1),
        ("Brett Favre", 0),
    ],
)
def test_drop_main_answer_counts_next_to_validated_ones(prediction, score):
    # In "nfl_1503" both validators gave two names, the main answer only one.
    row = _drop_row(["Matthew Stafford", "Brett Favre"])
    row["answer"] = _drop_row(["Matthew Stafford"])["answer"]
    assert _score_drop(row, prediction) == score


def test_drop_number_and_date_answers():
    date = {"day": "8", "month": "May", "year": "1945"}
    assert _score_drop(_drop_row("35"), 35) == 1
    assert _score_drop(_drop_row(date), "8 May 1945") == 1
    assert _score_drop(_drop_row(date), "1945") == 0


def test_drop_few_shot_example_shows_every_part():
    row = _drop_row(["Blake Bortles", "Marqise Lee"], validated=False)
    prompt = DROPTemplate.format_question(row, include_answer=True)
    assert prompt.endswith("Answer: Blake Bortles, Marqise Lee\n")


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
