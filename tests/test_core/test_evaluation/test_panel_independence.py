"""Tests for the experimental panel_independence().

The conformance cases come from the yoriai-measure-v2 vectors (see the header
of panel_independence_vectors.json): every case without a reference group,
with the outputs panel_independence() reports. They pin every number to the
published three decimals, including the random baseline.
"""

import json
import os

import pytest

from deepeval import evaluate
from deepeval.errors import DeepEvalError
from deepeval.evaluate.configs import (
    AsyncConfig,
    CacheConfig,
    DisplayConfig,
    ErrorConfig,
)
from deepeval.evaluate.panel_independence import (
    FAIL,
    PASS,
    _fmt,
    _measure,
    panel_independence,
)
from deepeval.evaluate.types import EvaluationResult, TestResult
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run import global_test_run_manager
from deepeval.test_run.api import Classification
from deepeval.tracing.api import MetricData

HERE = os.path.dirname(os.path.abspath(__file__))
with open(
    os.path.join(HERE, "panel_independence_vectors.json"), encoding="utf-8"
) as f:
    VECTORS = json.load(f)["cases"]


def _three(x):
    return None if x is None else _fmt(x)


@pytest.mark.parametrize(
    "case", VECTORS, ids=["vector-%d" % i for i in range(len(VECTORS))]
)
def test_conformance_vectors(case):
    inp, want = case["input"], case["expected"]
    abstain = (
        frozenset(w.lower() for w in (inp.get("abstain_labels") or [])) or None
    )

    def run():
        return _measure(
            inp["votes"],
            options=inp.get("options"),
            abstain=abstain,
            gold=inp.get("gold"),
            seed=inp.get("seed"),
        )

    if "error" in want:
        with pytest.raises(ValueError):
            run()
        return
    got = run()
    assert len(got.judges) == want["voters"]
    assert got.test_cases == want["questions"]
    assert _three(got.effective_judges) == want["effective_voters"]
    assert (
        _three(got.mean_pairwise_agreement) == want["mean_pairwise_agreement"]
    )
    assert _three(got.missing_verdict_rate) == want["abstain_rate"]
    assert got.seed == want["seed"]
    b = got.item_baseline
    assert {
        "mean": _three(b.mean),
        "p2_5": _three(b.p2_5),
        "p97_5": _three(b.p97_5),
        "draws": b.draws,
    } == want["item_baseline"]
    if "gold" not in want:
        assert got.expected is None
        return
    e, g, j = got.expected, want["gold"], want["joint_errors"]
    assert e.test_cases == g["questions"]
    assert {k: _three(v) for k, v in e.accuracy.items()} == g["accuracy"]
    assert _three(e.best_single_accuracy) == g["best_single_accuracy"]
    assert _three(e.majority_accuracy) == g["majority_accuracy"]
    assert e.split_test_cases == g["split_questions"]
    assert _three(e.mean_error_phi) == g["mean_error_phi"]
    assert e.pairs_used == g["pairs_used"] == j["pairs_used"]
    assert _three(e.kish_effective_judges) == g["kish_effective_voters"]
    assert e.joint_test_cases == j["questions"]
    assert e.all_wrong == j["all_wrong"]
    assert _three(e.all_wrong_share) == j["all_wrong_share"]
    assert e.pairs_possible == j["pairs_possible"]
    assert e.kish_above_judges == j["kish_above_voters"]


@pytest.fixture
def experimental(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_MODE", "experimental")


def _metric(name, model, success, error=None):
    return MetricData(
        name=name,
        threshold=0.5,
        score=None if success is None else (0.9 if success else 0.1),
        success=success,
        evaluationModel=model,
        error=error,
    )


def _result(name, verdicts, metadata=None):
    """verdicts: judge model -> True (pass), False (fail), None (errored)."""
    return TestResult(
        name=name,
        success=True,
        conversational=False,
        metrics_data=[
            _metric(
                "Grounded [GEval]",
                model,
                ok,
                error="timeout" if ok is None else None,
            )
            for model, ok in verdicts.items()
        ],
        metadata=metadata,
    )


A, B, C = "model-a", "model-b", "model-c"
JUDGE_A = "Grounded [GEval] (model-a)"
JUDGE_B = "Grounded [GEval] (model-b)"
JUDGE_C = "Grounded [GEval] (model-c)"

RUN = [
    _result("t0", {A: True, B: True, C: True}, {"exp": True, "cat": "x"}),
    _result("t1", {A: True, B: True, C: False}, {"exp": True, "cat": "x"}),
    _result("t2", {A: False, B: False, C: False}, {"exp": True, "cat": "x"}),
    _result("t3", {A: False, B: True, C: False}, {"exp": False, "cat": "y"}),
    _result("t4", {A: True, B: True, C: None}, {"exp": False, "cat": "y"}),
    _result("t5", {A: False, B: False, C: True}, {"exp": False, "cat": "z"}),
]

VOTES = {
    JUDGE_A: {"t0": PASS, "t1": PASS, "t2": FAIL, "t3": FAIL, "t4": PASS},
    JUDGE_B: {"t0": PASS, "t1": PASS, "t2": FAIL, "t3": PASS, "t4": PASS},
    JUDGE_C: {"t0": PASS, "t1": FAIL, "t2": FAIL, "t3": FAIL, "t4": None},
}
for judge, verdict in ((JUDGE_A, FAIL), (JUDGE_B, FAIL), (JUDGE_C, PASS)):
    VOTES[judge]["t5"] = verdict
EXPECTED = {"t0": PASS, "t1": PASS, "t2": PASS, "t3": FAIL}
EXPECTED.update({"t4": FAIL, "t5": FAIL})


def test_needs_experimental_mode(monkeypatch):
    monkeypatch.delenv("DEEPEVAL_MODE", raising=False)
    with pytest.raises(DeepEvalError, match="DEEPEVAL_MODE=experimental"):
        panel_independence(RUN)


def test_reads_metrics_as_judges(experimental):
    report = panel_independence(RUN)
    got = report.overall
    assert got.judges == [JUDGE_A, JUDGE_B, JUDGE_C]
    assert got.test_cases == 6
    assert got.expected is None
    assert report.by_category == {} and report.skipped_categories == {}
    # One errored metric is one missing verdict out of 18.
    assert got.missing_verdict_rate == pytest.approx(1 / 18)
    # The same numbers as the verdicts measured directly.
    direct = _measure(VOTES, options=[FAIL, PASS], abstain=frozenset())
    assert got == direct
    # An EvaluationResult reads the same.
    wrapped = EvaluationResult(
        test_results=RUN, confident_link=None, test_run_id=None
    )
    assert panel_independence(wrapped).overall == got


def test_expected_verdicts(experimental):
    got = panel_independence(RUN, expected_key="exp").overall.expected
    assert got.test_cases == 6
    assert got.accuracy == {
        JUDGE_A: pytest.approx(4 / 6),
        JUDGE_B: pytest.approx(3 / 6),
        JUDGE_C: pytest.approx(2 / 5),
    }
    assert got.best_single_accuracy == pytest.approx(4 / 6)
    # Majorities: t0 pass, t1 pass, t2 fail, t3 fail, t4 pass, t5 fail.
    assert got.majority_accuracy == pytest.approx(4 / 6)
    assert got.split_test_cases == 0
    # Every judge was wrong on t2 and t4 (C gave no verdict on t4).
    assert got.all_wrong == 2
    assert got.joint_test_cases == 6
    assert got.pairs_possible == 3
    direct = _measure(
        VOTES, options=[FAIL, PASS], abstain=frozenset(), gold=EXPECTED
    )
    assert got == direct.expected


def test_categories(experimental):
    report = panel_independence(RUN, expected_key="exp", category_key="cat")
    assert sorted(report.by_category) == ["x", "y"]
    assert report.skipped_categories == {
        "z": "needs two or more judges and two or more test cases; has 3 "
        "and 1"
    }
    x = report.by_category["x"]
    assert x.test_cases == 3
    sub = {j: {t: v[t] for t in ("t0", "t1", "t2")} for j, v in VOTES.items()}
    gold = {t: EXPECTED[t] for t in ("t0", "t1", "t2")}
    assert x == _measure(
        sub, options=[FAIL, PASS], abstain=frozenset(), gold=gold
    )
    # A given seed fixes each category's draws as seed|category.
    seeded = panel_independence(RUN, category_key="cat", seed="s")
    assert seeded.overall.seed == "s"
    assert seeded.by_category["x"].seed == "s|x"


def test_identical_judges_are_one_judge(experimental):
    run = [
        _result("t%d" % i, {A: ok, B: ok, C: ok})
        for i, ok in enumerate([True, False, True, True, False])
    ]
    got = panel_independence(run).overall
    assert got.effective_judges == pytest.approx(1.0)
    assert got.mean_pairwise_agreement == 1.0
    # Unanimous test cases stay unanimous however their verdicts are dealt.
    assert got.item_baseline.mean == pytest.approx(1.0)
    assert got.reading == "within"
    assert "3 judges on 5 test cases hold 1.000" in got.summary()


def test_classifiers(experimental):
    def labelled(name, labels, expected):
        return TestResult(
            name=name,
            success=True,
            conversational=False,
            metrics_data=None,
            classifications=[
                Classification(
                    name="Topic",
                    label=label,
                    expectedLabel=expected,
                    evaluationModel=model,
                )
                for model, label in labels.items()
            ],
        )

    run = [
        labelled("t0", {A: "billing", B: "billing"}, "billing"),
        labelled("t1", {A: "billing", B: "refund"}, "refund"),
        labelled("t2", {A: "shipping", B: "refund"}, "shipping"),
    ]
    got = panel_independence(run, classifiers=True).overall
    assert got.judges == ["Topic (model-a)", "Topic (model-b)"]
    votes = {
        "Topic (model-a)": {"t0": "billing", "t1": "billing", "t2": "shipping"},
        "Topic (model-b)": {"t0": "billing", "t1": "refund", "t2": "refund"},
    }
    gold = {"t0": "billing", "t1": "refund", "t2": "shipping"}
    assert got == _measure(votes, abstain=frozenset(), gold=gold)
    assert got.expected.accuracy == {
        "Topic (model-a)": pytest.approx(2 / 3),
        "Topic (model-b)": pytest.approx(2 / 3),
    }


def test_rejects_runs_without_a_panel(experimental):
    one_judge = [_result("t%d" % i, {A: True}) for i in range(3)]
    with pytest.raises(ValueError, match="two or more judges"):
        panel_independence(one_judge)
    with pytest.raises(ValueError, match="unique name"):
        panel_independence(RUN + [RUN[0]])
    with pytest.raises(ValueError, match="no judge named nope"):
        panel_independence(RUN, judges=["nope"])
    with pytest.raises(ValueError, match="expected verdict"):
        panel_independence(RUN, expected_key="missing")


def test_keeps_the_judges_asked_for(experimental):
    got = panel_independence(RUN, judges=[JUDGE_A, JUDGE_C]).overall
    assert got.judges == [JUDGE_A, JUDGE_C]
    votes = {j: VOTES[j] for j in (JUDGE_A, JUDGE_C)}
    assert got == _measure(votes, options=[FAIL, PASS], abstain=frozenset())


class StubJudge(BaseMetric):
    """A judge whose verdicts are written in each test case's metadata."""

    threshold = 0.5

    def __init__(self, evaluation_model):
        # Named as the attribute, so evaluate() can copy the metric.
        self.evaluation_model = evaluation_model

    @property
    def __name__(self):
        return "Grounded [GEval]"

    def measure(self, test_case, *args, **kwargs):
        verdict = test_case.metadata["verdicts"][self.evaluation_model]
        if verdict is None:
            self.error = "timeout"
            raise RuntimeError("timeout")
        self.score = 1.0 if verdict else 0.0
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)


@pytest.fixture
def quiet_test_run(monkeypatch):
    global_test_run_manager.reset()
    monkeypatch.setattr(
        global_test_run_manager,
        "wrap_up_test_run",
        lambda *a, **k: (None, None),
    )
    yield
    global_test_run_manager.reset()


@pytest.mark.parametrize("run_async", [False, True])
def test_reads_an_evaluate_run(experimental, quiet_test_run, run_async):
    rows = {
        "t0": ({A: True, B: True, C: True}, True),
        "t1": ({A: True, B: True, C: False}, True),
        "t2": ({A: False, B: False, C: False}, True),
        "t3": ({A: False, B: True, C: False}, False),
        "t4": ({A: True, B: True, C: None}, False),
        "t5": ({A: False, B: False, C: True}, False),
    }
    cases = [
        LLMTestCase(
            name=name,
            input="question",
            actual_output="answer",
            metadata={"verdicts": verdicts, "exp": expected},
        )
        for name, (verdicts, expected) in rows.items()
    ]
    result = evaluate(
        cases,
        metrics=[StubJudge(A), StubJudge(B), StubJudge(C)],
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
        cache_config=CacheConfig(use_cache=False, write_cache=False),
        error_config=ErrorConfig(ignore_errors=True),
    )
    got = panel_independence(result, expected_key="exp").overall
    assert got == _measure(
        VOTES, options=[FAIL, PASS], abstain=frozenset(), gold=EXPECTED
    )


def test_a_classifier_with_several_labels_is_one_judge(experimental):
    def entry(label, model, expected):
        return Classification(
            name="Topic",
            label=label,
            expectedLabel=expected,
            evaluationModel=model,
        )

    def case(name, entries):
        return TestResult(
            name=name,
            success=True,
            conversational=False,
            metrics_data=None,
            classifications=entries,
        )

    # Only the first label of a classifier carries its model.
    run = [
        case(
            "t0",
            [entry("billing", A, "billing"), entry("refund", None, "billing")]
            + [entry("billing", B, "billing")],
        ),
        case(
            "t1", [entry("refund", A, "refund"), entry("refund", B, "refund")]
        ),
        case(
            "t2", [entry("billing", A, "refund"), entry("refund", B, "refund")]
        ),
    ]
    got = panel_independence(run, classifiers=True).overall
    assert got.judges == ["Topic (model-a)", "Topic (model-b)"]
    votes = {
        "Topic (model-a)": {"t0": None, "t1": "refund", "t2": "billing"},
        "Topic (model-b)": {"t0": "billing", "t1": "refund", "t2": "refund"},
    }
    gold = {"t0": "billing", "t1": "refund", "t2": "refund"}
    assert got == _measure(votes, abstain=frozenset(), gold=gold)


def test_a_label_named_like_an_outcome_is_not_a_majority():
    # A tie on t1, and the expected label is literally "split".
    votes = {
        "a": {"t0": "split", "t1": "split", "t2": "x"},
        "b": {"t0": "split", "t1": "x", "t2": "x"},
    }
    gold = {"t0": "split", "t1": "split", "t2": "x"}
    got = _measure(votes, abstain=frozenset(), gold=gold).expected
    assert got.split_test_cases == 1
    assert got.majority_accuracy == pytest.approx(2 / 3)
