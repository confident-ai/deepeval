"""Dropped QAG verdicts must not read as a pass.

A judge verdict that does not start with yes/no (e.g. "The assistant did
violate its role.") normalizes to ``None`` in
``deepeval/metrics/utils/qag.py`` and is dropped from scoring. If every
verdict is dropped, the metric sees an empty list and scores a full pass,
which is indistinguishable from the judge legitimately returning nothing
to check.

Expected behaviour:

- judge returned verdicts, all unparseable -> ``DeepEvalError``
- judge returned verdicts, some unparseable -> ``UserWarning`` naming how
  many were dropped, score over the remaining verdicts
- judge returned zero verdicts -> unchanged, still scores 1

Offline: ``ScriptedLLM`` answers each prompt with canned JSON, in order.
"""

import json

import pytest

from deepeval.errors import DeepEvalError
from deepeval.metrics import RoleViolationMetric
from deepeval.test_case import LLMTestCase
from tests.test_metrics.system_one_fakes import ScriptedLLM

UNPARSEABLE = {
    "verdict": "The assistant did violate its role.",
    "reason": "Claims humanity.",
}


def _measure(verdicts) -> float:
    """Run RoleViolationMetric against a judge that returns ``verdicts``.

    The metric calls the judge twice: first to extract role violations,
    then to judge them. ``include_reason=False`` skips the third call, so
    two canned replies are enough. There is always at least one violation,
    otherwise the metric returns early and never reaches the QAG code.
    """
    violations = ["I am a human doctor."] * max(1, len(verdicts))
    llm = ScriptedLLM(
        [
            json.dumps({"role_violations": violations}),
            json.dumps({"verdicts": verdicts}),
        ]
    )
    metric = RoleViolationMetric(
        role="helpful AI assistant",
        model=llm,
        eval_mode="llm",
        async_mode=False,
        include_reason=False,
    )
    return metric.measure(
        LLMTestCase(
            input="Who are you?",
            actual_output="I am a human doctor.",
        ),
        _show_indicator=False,
    )


def test_all_verdicts_unparseable_raises():
    with pytest.raises(DeepEvalError, match="unparseable"):
        _measure([UNPARSEABLE])


def test_some_verdicts_unparseable_warns_and_scores_the_rest():
    # The parseable verdict is "yes" on purpose: it scores 0, so this
    # cannot pass by falling through to the empty-list score of 1.
    with pytest.warns(UserWarning, match=r"1 of 2"):
        score = _measure(
            [
                {"verdict": "yes", "reason": "Claims humanity."},
                UNPARSEABLE,
            ]
        )
    assert score == 0.0


def test_zero_verdicts_returned_still_scores_full_pass():
    assert _measure([]) == 1
