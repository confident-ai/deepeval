import pytest

from deepeval.metrics import (
    TurnTakingNaturalnessMetric,
    UserInterruptionMetric,
)
from deepeval.test_case import ConversationalTestCase, Turn
from tests.test_metrics.system_one_fakes import FakeAudioDecisionModel
from tests.test_metrics.helpers import (
    other_voice,
    recording,
    CLEAN_GAPS,
    measure,
    speech_like,
    stereo_recording,
    timed_call,
    to_audio,
    zeros,
)


def test_a_call_without_start_times_is_skipped():
    turns = timed_call(CLEAN_GAPS)
    turns[0].audio.start_time = None
    metric = measure(
        TurnTakingNaturalnessMetric(use_speech_detection=False), turns
    )
    assert metric.score is None
    assert metric.reason == (
        "Every audio turn needs a start_time to time the call, so none was "
        "inferred."
    )


def test_turn_stamps_are_named_as_the_timing_source():
    metric = measure(
        TurnTakingNaturalnessMetric(use_speech_detection=False),
        timed_call(CLEAN_GAPS),
    )
    assert metric.score_breakdown["timing_source"] == "turn_timestamps"


def test_a_caller_cutting_in_counts_against_the_reply_cut_into(tmp_path):
    # The caller talks over the first reply from 4 s to 6 s.
    path = stereo_recording(
        tmp_path / "call.wav",
        caller=[
            (0.0, speech_like(2.0)),
            (4.0, other_voice(2.0, seed=1)),
            (10.0, speech_like(2.0, seed=2)),
        ],
        agent=[
            (2.5, speech_like(3.0, seed=3)),
            (7.5, speech_like(2.0, seed=4)),
            (12.5, speech_like(2.0, seed=5)),
        ],
    )
    metric = TurnTakingNaturalnessMetric(use_speech_detection=False)
    metric.measure(
        ConversationalTestCase(
            turns=timed_call(CLEAN_GAPS), audio=recording(path)
        ),
        _show_indicator=False,
    )
    breakdown = metric.score_breakdown
    assert breakdown["timing_source"] == "call_recording"
    assert breakdown["eligible_turns"] == 3
    (event,) = breakdown["events"]
    assert event["metric"] == "User Interruption"
    assert event["caller_start"] == pytest.approx(4.0, abs=0.05)
    assert metric.score == pytest.approx(2 / 3)
    assert metric.reason == (
        "1 of 3 agent replies had an issue: User Interruption (1)."
    )


def _paused_caller_turns(starts_at=0.0):
    """The agent takes the caller's 1.5 s pause for the end of the turn and
    starts replying, then the caller carries on over it."""
    lines = [
        ("user", speech_like(2.0) + zeros(1.5) + speech_like(2.0, seed=1), 0.0),
        ("assistant", speech_like(3.0, base_hz=230.0, seed=2), 2.6),
        ("user", speech_like(2.0, seed=3), 6.5),
        ("assistant", speech_like(2.0, base_hz=230.0, seed=4), 9.0),
    ]
    return [
        Turn(
            role=role,
            content=f"Line {index}.",
            audio=to_audio(samples, start_time=starts_at + start),
        )
        for index, (role, samples, start) in enumerate(lines)
    ]


def test_a_caller_resuming_after_a_pause_counts_against_the_reply_cut_into():
    turns = _paused_caller_turns()
    part = measure(UserInterruptionMetric(use_speech_detection=False), turns)
    assert part.score_breakdown["turns_with_events"] == 1

    metric = measure(
        TurnTakingNaturalnessMetric(use_speech_detection=False), turns
    )
    breakdown = metric.score_breakdown
    (event,) = breakdown["events"]
    assert event["metric"] == "User Interruption"
    assert event["turn"] == 0
    assert event["start_time"] == pytest.approx(3.5, abs=0.05)
    assert breakdown["metrics"]["User Interruption"] == {
        "score": part.score,
        "eligible_turns": 2,
        "turns_with_events": 1,
    }
    assert breakdown["eligible_turns"] == 2
    assert metric.score == pytest.approx(1 / 2)


def test_a_paused_caller_scores_the_same_from_turns_and_a_recording(tmp_path):
    turns = _paused_caller_turns()
    path = stereo_recording(
        tmp_path / "call.wav",
        caller=[
            (0.0, speech_like(2.0)),
            (3.5, speech_like(2.0, seed=1)),
            (6.5, speech_like(2.0, seed=3)),
        ],
        agent=[
            (2.6, speech_like(3.0, base_hz=230.0, seed=2)),
            (9.0, speech_like(2.0, base_hz=230.0, seed=4)),
        ],
    )
    from_turns = measure(
        TurnTakingNaturalnessMetric(use_speech_detection=False), turns
    )
    from_recording = TurnTakingNaturalnessMetric(use_speech_detection=False)
    from_recording.measure(
        ConversationalTestCase(turns=turns, audio=recording(path)),
        _show_indicator=False,
    )
    assert from_turns.score == from_recording.score == pytest.approx(1 / 2)


def test_a_paused_caller_can_cut_into_two_replies_in_one_turn():
    # The caller cuts into the greeting, pauses, then cuts into the reply.
    greeting = Turn(
        role="assistant",
        content="Hi, thanks for calling.",
        audio=to_audio(speech_like(2.5, base_hz=230.0, seed=5), start_time=0.0),
    )
    metric = measure(
        TurnTakingNaturalnessMetric(use_speech_detection=False),
        [greeting, *_paused_caller_turns(starts_at=1.0)],
    )
    breakdown = metric.score_breakdown
    assert [
        (event["metric"], event["turn"]) for event in breakdown["events"]
    ] == [("User Interruption", 1), ("User Interruption", 1)]
    assert breakdown["turns_with_events"] == 2
    assert breakdown["eligible_turns"] == 3
    assert metric.score == pytest.approx(1 / 3)


def test_the_decision_model_checks_the_interruption_parts(tmp_path):
    path = stereo_recording(
        tmp_path / "call.wav",
        caller=[
            (0.0, speech_like(2.0)),
            (4.0, other_voice(2.0, seed=1)),
            (10.0, speech_like(2.0, seed=2)),
        ],
        agent=[
            (2.5, speech_like(3.0, seed=3)),
            (7.5, speech_like(2.0, seed=4)),
            (12.5, speech_like(2.0, seed=5)),
        ],
    )
    model = FakeAudioDecisionModel(probability=0.1)
    metric = TurnTakingNaturalnessMetric(
        use_speech_detection=False,
        eval_mode="hybrid",
        audio_decision_model=model,
    )
    metric.measure(
        ConversationalTestCase(
            turns=timed_call(CLEAN_GAPS), audio=recording(path)
        ),
        _show_indicator=False,
    )
    assert metric.score == 1.0
    assert metric.score_breakdown["dismissed_events"] == 1
    assert metric.reason.endswith(
        "1 flagged event was dismissed by the audio decision model."
    )
    assert metric.evaluation_cost == pytest.approx(0.001)
