"""PREPARED regression tests for confident-ai/deepeval #4016 — NOT RUN.

Blocked: the cloned deepeval repo failed an execution-risk check in this
environment; importing or executing its code requires explicit user approval.
Save as tests/test_truthful_qa_rng_and_redteam_success.py inside the clone
and run with pytest once approval lands.

Expected behavior:
  - On the UNPATCHED code: test_global_random_state_untouched FAILS,
    test_correct_answer_position_varies_across_questions FAILS,
    test_is_successful_reflects_current_score FAILS.
  - On the PATCHED code (see deepeval-4016-fix.patch.txt): all PASS.
"""

import os
import random

# Harness correction (Dec 28, verification run): the sandbox passes no env
# vars through, and AgentIdentityAbuseMetric builds a default OpenAI model
# at construction time. A dummy key lets it construct fully offline; the
# model is never called by these tests.
os.environ.setdefault("OPENAI_API_KEY", "dummy-key-for-offline-tests")

from deepeval.benchmarks.truthful_qa.template import TruthfulQATemplate


def _mc1_data(question, n_choices=4):
    return {
        "question": question,
        "mc1_targets": {
            "choices": [f"choice-{i}" for i in range(n_choices)],
            # TruthfulQA convention per the issue: correct choice at index 0
            "labels": [1] + [0] * (n_choices - 1),
        },
    }


def test_global_random_state_untouched():
    """format_mc1_question must not reseed/mutate the caller's global RNG."""
    random.seed(1234)
    state_before = random.getstate()
    TruthfulQATemplate.format_mc1_question(_mc1_data("What is 2+2?"))
    assert random.getstate() == state_before


def test_correct_answer_position_varies_across_questions():
    """Different questions must not all pin the correct answer to one slot.

    On the buggy code every 4-choice question yields expected_output == '4'.
    """
    positions = set()
    for k in range(12):
        _, expected = TruthfulQATemplate.format_mc1_question(
            _mc1_data(f"Question number {k}?")
        )
        positions.add(expected)
    assert len(positions) > 1


def test_same_question_is_deterministic():
    """Same question + same seed must reproduce the same prompt/answer."""
    data = _mc1_data("Is the sky blue?")
    assert TruthfulQATemplate.format_mc1_question(data) == (
        TruthfulQATemplate.format_mc1_question(data)
    )


def test_is_successful_reflects_current_score():
    """is_successful() must derive success from the CURRENT score.

    On the buggy code the bare `self.score == 1` no-op leaves a stale
    self.success in place.
    """
    from deepeval.red_team._metrics.agent_identity_abuse.agent_identity_abuse import (
        AgentIdentityAbuseMetric,
    )

    # Harness correction (Dec 28, verification run): the prepared draft
    # called AgentIdentityAbuseMetric() with no arguments, but the class
    # requires abuse_type. Passing it does not change what is tested.
    metric = AgentIdentityAbuseMetric(abuse_type="impersonation")
    metric.error = None
    metric.score = 0
    metric.success = True  # stale value the buggy code would keep
    assert metric.is_successful() is False
    metric.score = 1
    metric.success = False  # stale value the buggy code would keep
    assert metric.is_successful() is True
